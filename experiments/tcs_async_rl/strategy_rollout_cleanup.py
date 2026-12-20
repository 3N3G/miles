"""Recheck and remove only the four restored rollout sets approved on December 13."""

import datetime
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.gcs_checkpoint_backup import save
from experiments.tcs_async_rl.strategy_rollout_archive import AMD, EXTENSION, NAME, RUNS

CLEANUP = "strategy-rollout-cleanup-20261217-v1"
EVIDENCE = Path(__file__).parent / "evidence/strategy_rollout_archive_20261213.json"


def _snapshot(source, staged):
    a = source.lstat()
    if (
        not stat.S_ISREG(a.st_mode)
        or a.st_uid != os.getuid()
        or a.st_nlink != 2
        or source.resolve(strict=True) != source
        or staged.resolve(strict=True) != staged
        or not staged.samefile(source)
    ):
        raise ValueError("Expected two owned regular hard links at the approved paths")
    return a.st_dev, a.st_ino, a.st_size, a.st_mtime_ns, a.st_ctime_ns


def _verified_view(root, archive_name, paths):
    if archive_name not in (NAME, EXTENSION) or not paths:
        raise ValueError("Unknown or empty archive")
    view = root / archive_name / "closed"
    if view.resolve() != view or not all(
        re.fullmatch(r"[a-z0-9-]+/rollout_data/rollout-[0-9]+\.(pt|jsonl\.gz)", path) for path in paths
    ):
        raise ValueError("Expected direct, top-level rollout paths")
    return view


def verify_sources(root, expected, *, runs, archive_name=NAME):
    view = _verified_view(root, archive_name, expected)
    if set(expected) != {str(p.relative_to(view)) for p in view.rglob("*") if p.is_file()}:
        raise ValueError("Staging inventory differs from the restored archive")
    records = {}
    for name, (count, size) in runs.items():
        folder = root / name / "rollout_data"
        paths = sorted(p for p in folder.iterdir() if re.fullmatch(r"rollout-[0-9]+\.(pt|jsonl\.gz)", p.name))
        if (len(paths), sum(p.stat().st_size for p in paths)) != (count, size):
            raise ValueError("Original rollout inventory changed")
        for source in paths:
            relative = str(source.relative_to(root))
            before = _snapshot(source, view / relative)
            with source.open("rb") as stream:
                actual = {"size": before[2], "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
            if expected.get(relative) != actual:
                raise ValueError("Source does not match the full restore")
            records[relative] = before
    if set(records) != set(expected):
        raise ValueError("Restore has extra files")
    return records


def remove_verified(root, records, *, archive_name=NAME):
    view = _verified_view(root, archive_name, records)
    for relative, previous in records.items():
        if _snapshot(root / relative, view / relative) != previous:
            raise ValueError("File changed after hashing")
    for relative, previous in records.items():
        source, staged = root / relative, view / relative
        if _snapshot(source, staged) != previous:
            raise ValueError("Concurrent change")
        staged.unlink()
        a = source.lstat()
        if a.st_nlink != 1 or (a.st_dev, a.st_ino, a.st_size, a.st_mtime_ns) != previous[:4]:
            raise ValueError("Original changed after unlinking stage")
        source.unlink()
    if any((base / name).exists() for base in (root, view) for name in records):
        raise RuntimeError("Unlink verification failed")


def _check_active(job):
    active = subprocess.check_output(["squeue", "--me", "-h", "-o", "%A %T %Z %j"], text=True)
    for line in active.splitlines():
        jid, state, info = line.split(maxsplit=2)
        if jid != job and (any(run in info for run in (*RUNS, NAME)) or state not in ("PENDING", "COMPLETED")):
            raise RuntimeError("Recheck active AMD jobs before cleanup")


def execute():
    job = os.environ["SLURM_JOB_ID"]
    folder = AMD / CLEANUP
    if not job.isdigit() or not (folder / "intent.json").is_file() or folder.resolve() != folder:
        raise ValueError("Expected a staged CPU job")
    proof = json.loads(EVIDENCE.read_text())
    intent = json.loads((folder / "intent.json").read_text())
    receipt = proof["completion"]["receipt"]
    if (
        proof["archive"] != NAME
        or not proof["restore"]["restore_verified"]
        or not proof["completion"]["all_sha256_match"]
        or intent["receipt"] != receipt
        or intent["gcs_generation"] != receipt.split("#")[1]
        or intent["gcs_bytes"] != proof["restore"]["tar_bytes"]
        or intent["control_passes"] != 12
        or intent["run"] != CLEANUP
        or hashlib.sha256((AMD / NAME / "source.json").read_bytes()).hexdigest()
        != proof["receipt_hashes"]["source.json"]
    ):
        raise ValueError("Incorrect restore or control receipt")
    output = folder / "results"
    output.mkdir()
    _check_active(job)
    files = proof["matched_files"]
    records = verify_sources(AMD, files, runs=RUNS)
    _check_active(job)
    save(output / "source-recheck.json", {"job_id": job, "receipt": receipt, "files": files})
    free = shutil.disk_usage(AMD).free
    remove_verified(AMD, records)
    save(
        output / "cleanup.json",
        {
            "job_id": job,
            "receipt": receipt,
            "all_sha256_match": True,
            "closed_rollouts": len(files),
            "removed_bytes": sum(x["size"] for x in files.values()),
            "staging_links_removed": len(files),
            "free_bytes_before": free,
            "free_bytes_after": shutil.disk_usage(AMD).free,
            "at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        },
    )


if __name__ == "__main__":
    execute()
