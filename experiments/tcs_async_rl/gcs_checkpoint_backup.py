"""Publish closed TCS artifacts and verify a complete streamed GCS restore.

The existing push-run helper owns publication. Large tar files never land on
the VM. This worker does not delete sources, submit jobs, or change training.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import re
import subprocess
import tarfile
from pathlib import Path

from experiments.tcs_async_rl.rl_artifacts import _atomic_bytes


def save(path, value):
    _atomic_bytes(path, (json.dumps(value, indent=2) + "\n").encode())


class DigestReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.size = 0

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        self.size += len(data)
        return data


def verify_restore(stream, expected_sha256):
    """Read every restored byte and every regular tar member, without extraction."""
    reader = DigestReader(stream)
    files = {}
    with tarfile.open(fileobj=reader, mode="r|") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if not member.isfile() or name in files or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Archive contains an unsafe or repeated member")
            digest = hashlib.sha256()
            size = 0
            with archive.extractfile(member) as restored:
                for block in iter(lambda: restored.read(1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
            if size != member.size:
                raise ValueError("Incomplete restored member")
            files[name] = {"size": size, "sha256": digest.hexdigest()}
    while reader.read(1024 * 1024):
        pass
    if not files or reader.digest.hexdigest() != expected_sha256:
        raise ValueError("Complete restored tar SHA-256 differs from its pinned URI")
    return {"tar_sha256": expected_sha256, "tar_bytes": reader.size, "files": files,
            "restored_file_count": len(files), "restored_file_bytes": sum(f["size"] for f in files.values())}


def archive_one(item, directory):
    log = directory / (item["id"] + ".log")
    command = ["push-run", "miles", item["run"], item["stage"], item["source"]]
    if item.get("host"):
        command.extend(["--from", item["host"]])
    with log.open("ab") as output:
        published = subprocess.run(command, stdout=subprocess.PIPE, stderr=output, text=True, check=True)
        output.write(published.stdout.encode())
        receipts = re.findall(r"^gs://cmu-gpucloud-geney/research-artifacts/\S+\.tar#[0-9]+$",
                              published.stdout, flags=re.MULTILINE)
        if len(receipts) != 1:
            raise ValueError("Publication did not return exactly one generation-pinned receipt")
        receipt = receipts[0]
        # Keep the successful publication receipt even if its later restore fails.
        save(directory / (item["id"] + ".publication.json"), {"receipt": receipt, "item": item})
        expected_sha = receipt.rsplit("/", 1)[1].split(".tar#", 1)[0]
        with subprocess.Popen(["gcloud", "storage", "cat", receipt], stdout=subprocess.PIPE, stderr=output) as download:
            try:
                restored = verify_restore(download.stdout, expected_sha)
                if download.wait() != 0:
                    raise ValueError("GCS restore process failed")
            except BaseException:
                download.kill()
                download.wait()
                raise
    if "expected_files" in item:
        expected = item["expected_files"]
        actual = {name: row["size"] for name, row in restored["files"].items()}
        if expected != actual:
            raise ValueError("Restored file inventory differs from the pinned source inventory")
    result = {"item": item, "receipt": receipt, "restore_verified": True, **restored}
    save(directory / (item["id"] + ".verified.json"), result)
    return result


def notify(plan, directory, status):
    owner = plan["owner"]
    if owner["thread_id"] != owner["session_uuid"] or not owner["notification_enabled"]:
        raise ValueError("Notification must target the recorded owning thread")
    intent = directory / "wake-intent.json"
    if intent.exists():
        return
    message = (
        f"Automatic Flame bucket archive notification: {directory.name} is {status}. "
        f"Resume tcs-async-rl-recon from {directory}/plan.json and completion.json. "
        "Verify actual generation-pinned GCS receipts and full streamed restore checks. "
        "Record completed and failed stages in the registry. No source deletion or GPU submission "
        "is authorized by this notification. Preserve checkpoints22,136,64 on AMD. "
        "The medium/hard run was unsubmitted at archive start. Read current workstream and receipts "
        "before acting, and report remaining storage and research decisions to the user. "
        "The user authorized quiet owning-thread archive notifications for this task."
    )
    save(intent, {"thread_id": owner["thread_id"], "status": status, "message": message})
    result = subprocess.run(["codex", "queue", "--thread", owner["thread_id"], "--message", message, "--resume"],
                            capture_output=True, text=True, timeout=30)
    save(directory / "wake-receipt.json", {"returncode": result.returncode,
                                          "stdout": result.stdout, "stderr": result.stderr})
    result.check_returncode()


def run(directory):
    plan = json.loads((directory / "plan.json").read_text())
    results, failures = [], []
    for item in plan["items"]:
        save(directory / "progress.json", {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                                           "current": item["id"], "completed": len(results), "failed": len(failures)})
        existing = directory / (item["id"] + ".verified.json")
        try:
            if existing.exists():
                prior = json.loads(existing.read_text())
                if prior["item"] != item or prior.get("restore_verified") is not True:
                    raise ValueError("Existing result does not match this frozen plan")
                results.append(prior)
            else:
                results.append(archive_one(item, directory))
        except Exception as error:
            failures.append({"item": item, "error": str(error)})
            save(directory / (item["id"] + ".failure.json"), failures[-1])
    status = "COMPLETED" if not failures else "FAILED"
    save(directory / "completion.json", {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                                          "status": status, "results": results, "failures": failures,
                                          "sources_deleted": 0, "gpu_jobs_submitted": 0})
    notify(plan, directory, status)
    if failures:
        raise RuntimeError("One or more archive stages failed; successful stages remain preserved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(directory)
