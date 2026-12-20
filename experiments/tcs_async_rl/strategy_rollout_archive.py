"""Stage an exact inventory of completed rollout batches and check a complete Flame restore.

The CPU stage uses hard links. Neither stage removes any source or checkpoint.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from experiments.tcs_async_rl.gcs_checkpoint_backup import archive_one, save
from experiments.tcs_async_rl.watch_group import ACTIVE, remote_state

NAME = "strategy-rollouts-20261213-v1"
AMD = Path("/work1/aviralkumar/geney/tcs-async-rl/runs")
EXTENSION = "strategy-rollouts-20261220-v1"
PROPOSAL = Path(__file__).parent / "evidence/strategy_amd_space_proposal_20261220.json"
VM_RUNS = Path.home() / ".cache/miles/tcs-async-rl/runs"
# Count and byte size before hashing. Refuse another version of the data.
RUNS = {
    "easy-medium-236-v1": (38, 7524882856),
    "easy-medium-236-v2": (24, 5093648673),
    "cap-penalty-236-v1": (28, 5443238583),
    "easy-medium-group8-v3": (46, 8381193795),
}


def extension_inventory(path, proposal):
    """Check the exact relative paths, sizes and link counts on both hosts."""
    raw = path.read_bytes()
    if proposal["source_root"] != str(AMD) or hashlib.sha256(raw).hexdigest() != proposal["inventory_sha256"]:
        raise ValueError("Inventory does not match the proposed scope")
    sizes = {}
    totals = {name: [0, 0] for name in proposal["runs"]}
    for line in raw.decode().splitlines():
        name, size, links = line.split()
        run = name.split("/")[0]
        if (
            not re.fullmatch(r"[a-z0-9-]+/rollout_data/rollout-[0-9]+\.(pt|jsonl\.gz)", name)
            or run not in totals or name in sizes or links != "1" or int(size) <= 0
        ):
            raise ValueError("Out-of-scope or repeated rollout")
        sizes[name] = int(size)
        totals[run][0] += 1
        totals[run][1] += int(size)
    if (
        {run: dict(files=n, bytes=b) for run, (n, b) in totals.items()} != proposal["runs"]
        or len(sizes) != proposal["files"] or sum(sizes.values()) != proposal["size_bytes"]
    ):
        raise ValueError("Incomplete rollout set")
    return sizes


def stage(base, expected, *, archive_name=NAME, inventory=None):
    view = base / archive_name / "closed"
    if view.resolve() != view:
        raise ValueError("Indirect staging directory")
    files = {}
    for run, totals in expected.items():
        folder = base / run / "rollout_data"
        if folder.resolve(strict=True) != folder:
            raise ValueError("Indirect rollout root")
        paths = sorted(path for path in folder.iterdir() if re.fullmatch(r"rollout-\d+\.(pt|jsonl\.gz)", path.name))
        if any(not p.is_file() or p.is_symlink() or p.stat().st_uid != os.getuid() for p in paths):
            raise ValueError("Foreign or indirect source")
        if (len(paths), sum(p.stat().st_size for p in paths)) != totals:
            raise ValueError(f"Inventory drift in {run}")
        for path in paths:
            relative = str(path.relative_to(base))
            before = path.stat()
            if inventory is not None and (inventory.get(relative) != before.st_size or before.st_nlink != 1):
                raise ValueError("Original file differs from the inventory")
            with path.open("rb") as source:
                sha = hashlib.file_digest(source, "sha256").hexdigest()
            dest = view / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                os.link(path, dest)
            if dest.is_symlink() or not dest.samefile(path) or before.st_mtime_ns != path.stat().st_mtime_ns:
                raise ValueError("Changed source or staging target")
            files[relative] = {"size": before.st_size, "sha256": sha}
    if any(p.is_symlink() for p in view.rglob("*")) or set(files) != {
        str(p.relative_to(view)) for p in view.rglob("*") if p.is_file()
    }:
        raise ValueError("Unexpected files in archive view")
    if inventory is not None and inventory != {k: v["size"] for k, v in files.items()}:
        raise ValueError("Unexpected rollout set")
    save(view.parent / "source.json", files)
    return files


def verify(files, restored):
    if not restored.get("restore_verified") or files != restored["files"]:
        raise ValueError("Restored rollout inventory or SHA256 differs from source")
    return {
        "receipt": restored["receipt"],
        "bytes": sum(f["size"] for f in files.values()),
        "count": len(files),
        "all_sha256_match": True,
        "source_deletions": 0,
    }


def archive(submission, directory):
    name = directory.name
    job = submission["job_id"]
    for _attempt in range(240):
        state = remote_state(job)
        save(directory / "heartbeat.json", state)
        if state["state"] not in ACTIVE | {"UNKNOWN"}:
            break
        time.sleep(30)
    if state["state"] != "COMPLETED" or state["exit_code"] != "0:0":
        raise RuntimeError("Source hashing did not complete")
    files = json.loads(
        subprocess.check_output(["ssh", "amd", "cat", str(AMD / name / "source.json")], text=True, timeout=60)
    )
    if name == EXTENSION:
        sizes = extension_inventory(directory / "inventory.txt", json.loads(PROPOSAL.read_text()))
        if sizes != {k: v["size"] for k, v in files.items()}:
            raise ValueError("Source checksums cover a different inventory")
    elif name != NAME or len(files) != sum(n for n, _ in RUNS.values()) or sum(
        f["size"] for f in files.values()
    ) != sum(b for _, b in RUNS.values()):
        raise ValueError("Wrong original inventory")
    save(directory / "source.json", files)
    item = {
        "id": "rollouts",
        "run": name,
        "stage": "graded",
        "source": str(AMD / name / "closed"),
        "host": "amd",
        "expected_files": {name: f["size"] for name, f in files.items()},
    }
    restored = archive_one(item, directory)
    return verify(files, restored)


def worker(name=NAME):
    from experiments.tcs_async_rl.heldout_submit import SESSION

    directory = VM_RUNS / name
    submission = json.loads((directory / "submission.json").read_text())
    if (
        name not in {NAME, EXTENSION} or submission["session_uuid"] != SESSION
        or submission["remote_directory"] != str(AMD / name)
    ):
        raise ValueError("Unexpected job owner or path")
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((directory / file).exists() for file in ("completion.json", "rollouts.publication.json", "wake-intent.json")):
            raise ValueError("Existing publication or completion. Reconcile before retry.")
        try:
            report = {"status": "COMPLETED", **archive(submission, directory)}
        except Exception as error:
            report = {"status": "FAILED", "error_type": type(error).__name__, "source_deletions": 0}
        save(directory / "completion.json", report)
        message = (
            f"Automatic strategy storage notification. {name} {report['status']}. "
            f"Resume tcs-async-rl-recon from {directory}/submission.json and completion.json. "
            "Verify and register the CPU job, pinned Flame receipt and full SHA256 readback. "
            "This backup removes no AMD files. Check the current user decision in QUESTIONS.md and the owning "
            "thread before any cleanup. Require specific approval, an exact inventory and fresh source hashes "
            "matching the full readback. Preserve every checkpoint, individual answer, grade and tracker. "
            "For the last strategy allocation read the December 20 plan and all previous receipts. "
            "Check space, prior jobs, budget and all six controls before any launch. No duplicate or evaluation. "
            "User authorized quiet owning-thread archive notifications."
        )
        save(directory / "wake-intent.json", {"thread_id": SESSION, "message": message})
        result = subprocess.run(
            ["codex", "queue", "--thread", SESSION, "--message", message, "--resume"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        save(
            directory / "wake-receipt.json",
            {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr},
        )
        result.check_returncode()
        if report["status"] != "COMPLETED":
            raise RuntimeError("Archive needs inspection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "worker"))
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    if args.action == "stage":
        if not os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Stage only in a CPU allocation")
        if args.extension:
            proposal = json.loads(PROPOSAL.read_text())
            sizes = extension_inventory(AMD / EXTENSION / "inventory.txt", proposal)
            runs = {run: (data["files"], data["bytes"]) for run, data in proposal["runs"].items()}
            stage(AMD, runs, archive_name=EXTENSION, inventory=sizes)
        else:
            stage(AMD, RUNS)
    else:
        worker(EXTENSION if args.extension else NAME)
