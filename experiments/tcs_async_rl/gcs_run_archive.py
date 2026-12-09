"""Opt-in Flame archives for live TCS answers and closed training artifacts."""

import asyncio
import hashlib
import json
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from experiments.tcs_async_rl.gcs_checkpoint_backup import archive_one, save


def enabled(directory):
    config = directory / "approved-config.json"
    return config.exists() and json.loads(config.read_text()).get("artifact_archive", {}).get("backend") == "gcs"


def snapshot(directory, entries, *, stage):
    """Archive closed copies and fully restore them before any eviction."""
    fingerprint = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    receipts = directory / "gcs-receipts"
    receipts.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tcs-gcs-") as name:
        view = Path(name)
        for relative in entries:
            source, target = directory / relative, view / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            # Copy mutable metadata so the publish preflight reads closed bytes.
            shutil.copy2(source, target)
        result = archive_one({"id": stage + "-" + fingerprint, "run": directory.name, "stage": stage,
                              "source": str(view), "expected_files": {
                                  relative: (view / relative).stat().st_size for relative in entries}}, receipts)
        if result.get("restore_verified") is not True:
            raise ValueError("Snapshot lacks its complete restore check")
        return result


def weights(directory, remote_directory):
    receipts = directory / "gcs-receipts"
    receipts.mkdir(exist_ok=True)
    if (receipts / "final-weights.verified.json").exists():
        return json.loads((receipts / "final-weights.verified.json").read_text())
    source = str(remote_directory / "checkpoints")
    code = ("from pathlib import Path; import json; p=Path(" + repr(source) + "); "
            "print(json.dumps({str(f.relative_to(p)):f.stat().st_size for f in p.rglob('*') if f.is_file()}))")
    files = json.loads(subprocess.check_output(["ssh", "amd", "python3 -c " + shlex.quote(code)], text=True))
    if not files or "latest_checkpointed_iteration.txt" not in files or not any(x.endswith("/.metadata") for x in files):
        raise ValueError("No complete final checkpoint tree to archive")
    return archive_one({"id": "final-weights", "run": directory.name, "stage": "weights", "host": "amd",
                        "source": source, "expected_files": files}, receipts)


class AnswerArchive:
    """Share four bounded cloud transfers across all question scorers."""

    def __init__(self, directory, run_id, *, publish=archive_one):
        self.directory, self.run_id, self.publish = directory, run_id, publish
        self.semaphore = asyncio.Semaphore(4)
        self.tasks = {}
        directory.mkdir(parents=True, exist_ok=True)

    async def _publish(self, stage, identity, value):
        key = (stage, identity)
        if key not in self.tasks:
            async def perform():
                source = self.directory / stage / identity
                source.mkdir(parents=True, exist_ok=True)
                path = source / "example.json"
                save(path, value)
                receipts = self.directory / "receipts"
                receipts.mkdir(exist_ok=True)
                async with self.semaphore:
                    result = await asyncio.to_thread(
                        self.publish, {"id": stage + "-" + identity, "run": self.run_id, "stage": stage,
                                       "source": str(source), "expected_files": {"example.json": path.stat().st_size}}, receipts)
                # Only a fully restored cloud copy permits eviction of this VM duplicate.
                if result.get("restore_verified") is not True:
                    raise ValueError("GCS publication lacks its complete restore check")
                path.unlink()
                return result["receipt"]
            self.tasks[key] = asyncio.create_task(perform())
        try:
            return await asyncio.shield(self.tasks[key])
        except Exception:
            self.tasks.pop(key, None)
            raise

    async def before(self, question, request):
        value = {"question_key": question, "generation": request.get("raw_generation"),
                 "request": {k: v for k, v in request.items() if k != "raw_generation"},
                 "kind": "model_generation" if "raw_generation" in request else "scorer_control"}
        identity = hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        value["example_id"] = identity
        return identity, await self._publish("raw", identity, value)

    async def after(self, raw, result, directory):
        identity, receipt = raw
        files = {p.name: json.loads(p.read_text()) for p in directory.glob(result["identity"] + "*.json")}
        value = {"example_id": identity, "raw_receipt": receipt, "question_key": directory.name,
                 "result": result, "provider_and_rubric_receipts": files}
        return await self._publish("graded", identity, value)
