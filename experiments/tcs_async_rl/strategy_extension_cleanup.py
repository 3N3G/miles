"""Remove only December 20 batch copies after full restore and a second CPU hash pass."""

import datetime
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.gcs_checkpoint_backup import save
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.strategy_rollout_archive import AMD, EXTENSION, PROPOSAL, extension_inventory, verify
from experiments.tcs_async_rl.strategy_rollout_cleanup import remove_verified, verify_sources

CLEANUP = "strategy-rollout-cleanup-20261220-v1"
APPROVAL = PROPOSAL.with_name("strategy_rollout_cleanup_approval_20261220.json")
EVIDENCE = PROPOSAL.with_name("strategy_rollout_archive_20261220.json")


def read(path):
    return json.loads(path.read_bytes())


def checked_files(intent):
    approval = read(APPROVAL)
    proof = read(EVIDENCE)
    proposal = read(PROPOSAL)
    inventory = extension_inventory(AMD / EXTENSION / "inventory.txt", proposal)
    source = AMD / EXTENSION / "source.json"
    files = read(source)
    restored = proof["restore"]
    metadata = intent["metadata"]
    if not (
        intent["run"] == CLEANUP
        and intent["approval_sha256"] == file_sha256(APPROVAL)
        and approval["session_uuid"] == proof["submission"]["session_uuid"] == intent["session_uuid"]
        and approval["proof_sha256"] == file_sha256(EVIDENCE)
        and approval["archive"] == EXTENSION == proof["archive"]
        and approval["receipt"] == restored["receipt"] == intent["receipt"]
        and metadata == proof["pinned_metadata"]
        and restored["receipt"] == f"gs://cmu-gpucloud-geney/{metadata['name']}#{metadata['generation']}"
        and metadata["name"] == f"research-artifacts/miles/{EXTENSION}/graded/{restored['tar_sha256']}.tar"
        and int(metadata["size"]) == restored["tar_bytes"]
        and file_sha256(source) == proof["receipt_hashes"]["source.json"]
        and inventory == {k: v["size"] for k, v in files.items()}
        and approval["count"] == len(files) == restored["restored_file_count"]
        and approval["size_bytes"] == sum(inventory.values()) == restored["restored_file_bytes"]
        and proof["completion"] == dict(status="COMPLETED", **verify(files, dict(**restored, files=proof["matched_files"])))
    ):
        raise ValueError("Missing approval, changed archive or mismatched inventory")
    return files, {k: (v["files"], v["bytes"]) for k, v in proposal["runs"].items()}


def protected(root, runs, files):
    """Track checkpoint trees, state files and the untouched siblings of every batch."""
    paths = {}
    for run in set(runs) | {"easy-medium-group8-v3"}:
        tree = root / run / "checkpoints"
        if tree.is_dir():
            for entry in tree.rglob("*"):
                if entry.is_file():
                    paths[str(entry.relative_to(root))] = entry
        folder = root / run / "rollout_data"
        if folder.is_dir():
            for entry in folder.iterdir():
                key = str(entry.relative_to(root))
                if key not in files:
                    paths[key] = entry
    snapshot = {}
    for key, entry in paths.items():
        st = entry.lstat()
        snapshot[key] = [st.st_ino, st.st_size, st.st_mtime_ns, st.st_mode]
    return {
        "protected_entries": len(snapshot),
        "inventory_sha256": hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest(),
    }


def check_jobs(job, runs):
    jobs = subprocess.check_output(["squeue", "--me", "-h", "-o", "%A %T %Z %j"], text=True)
    for line in jobs.splitlines():
        jid, state, info = line.split(maxsplit=2)
        if jid != job and (state != "PENDING" or any(name in info for name in (*runs, EXTENSION, CLEANUP))):
            raise RuntimeError("Recheck other AMD jobs and file ownership")


def execute():
    job = os.environ["SLURM_JOB_ID"]
    folder = AMD / CLEANUP
    if not job.isdigit() or folder.resolve(strict=True) != folder:
        raise ValueError("Expected the dedicated CPU job")
    intent = read(folder / "intent.json")
    if intent["source_commit"] != subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip():
        raise ValueError("Unexpected cleanup source")
    files, runs = checked_files(intent)
    output = folder / "results"
    output.mkdir()
    check_jobs(job, runs)
    before = protected(AMD, runs, files)
    records = verify_sources(AMD, files, runs=runs, archive_name=EXTENSION)
    check_jobs(job, runs)
    save(output / "source-recheck.json", dict(job_id=job, receipt=intent["receipt"], files=files))
    free = shutil.disk_usage(AMD).free
    remove_verified(AMD, records, archive_name=EXTENSION)
    after = protected(AMD, runs, files)
    save(output / "cleanup.json", dict(
        job_id=job, receipt=intent["receipt"], all_sha256_match=True, closed_rollouts=len(files),
        removed_bytes=sum(v["size"] for v in files.values()), staging_links_removed=len(records),
        free_bytes_before=free, free_bytes_after=shutil.disk_usage(AMD).free,
        protected_before=before, protected_after=after, at_utc=datetime.datetime.now(datetime.UTC).isoformat(),
    ))
    if after != before:
        raise RuntimeError("Protected inventory changed during removal")


if __name__ == "__main__":
    execute()
