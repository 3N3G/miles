"""Bound VM storage by evicting immutable trace copies only after successful private upload.

The original artifacts stay on AMD. Hugging Face upload does not delete older
remote files. Each evicted copy records its bytes, checksum and immutable commit.
"""

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.archive_layout import LAYOUT_FILE, archive_paths, upload_view
from experiments.tcs_async_rl.rl_artifacts import _atomic_bytes, file_sha256

TRACE_BATCH_BYTES = 16 * 2**20
TRACE_DIRECTORIES = ("rollout_data", "evaluations")
VM_RESERVE_BYTES = 2**30
VM_STARTUP_RESERVE_BYTES = 5 * 2**30
VM_SAVE_RESERVE_BYTES = VM_RESERVE_BYTES + 512 * 2**20
VERIFICATION_REQUEST = "artifact-verification-request.json"
VERIFICATION_LOG = "artifact-verification.log"
PUBLICATION_RECEIPT = "archive-publication.json"


def invoke_upload(argv, *, capture_output, text, timeout, env):
    """On timeout, stop our upload wrapper and all of its client descendants."""
    with subprocess.Popen(
        argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=text, env=env, start_new_session=True
    ) as child:
        try:
            stdout, stderr = child.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            os.killpg(child.pid, signal.SIGKILL)
            stdout, stderr = child.communicate()
            raise subprocess.TimeoutExpired(argv, timeout, output=stdout, stderr=stderr) from error
        return subprocess.CompletedProcess(argv, child.returncode, stdout, stderr)


def vm_startup_reserve(config=None):
    minimum = VM_STARTUP_RESERVE_BYTES
    if config and config.get("resource_stop", {}).get("monitor_vm_storage"):
        archive = config["artifact_archive"]
        if not (archive["backend"] == "gcs" and archive["restore_before_vm_eviction"]
                and archive["raw_before_grading"] and config["incremental_archive"]
                and config["overrides"]["stop_after_save_trigger"]):
            raise ValueError("Bounded staging requires restored cloud traces and the live save guard")
        # The strategy pilot used about 387 MiB in 13,438 seconds. Budget 1,280 MiB for
        # 12 hours, plus room for the synchronized save and the trace transfer floor.
        minimum = VM_SAVE_RESERVE_BYTES + 1280 * 2**20
    return minimum


def require_vm_startup_space(directory, *, config=None):
    """Reject a new GPU submission before the VM lacks room for monitoring."""
    minimum = vm_startup_reserve(config)
    free = shutil.disk_usage(directory).free
    if free < minimum:
        raise RuntimeError(
            f"VM monitoring needs at least {minimum} free bytes before submission; "
            f"found {free}. Free verified cache space before allocating GPUs."
        )
    return free


def read_index(directory):
    path = directory / "archive-index.json"
    return json.loads(path.read_text()) if path.exists() else {}


def trace_paths(directory):
    return [
        p
        for folder in TRACE_DIRECTORIES
        for p in (directory / folder).rglob("*.gz")
        if p.is_file() and not p.is_symlink() and p.name.endswith((".jsonl.gz", ".generated.json.gz"))
    ]


def upload_run(directory, *, log_name="upload.log", invoke=invoke_upload):
    """Upload without deleting files, requiring an immutable private receipt."""
    from experiments.tcs_async_rl.gcs_run_archive import enabled, snapshot

    if enabled(directory):
        result = snapshot(directory, gcs_result_entries(directory, log_name), stage="results")
        _atomic_bytes(directory / PUBLICATION_RECEIPT, (json.dumps(result, indent=2) + "\n").encode())
        return result["receipt"]
    upload_cache = directory / ".cache/xet-upload"
    if upload_cache.is_symlink() or directory.resolve() not in upload_cache.resolve().parents:
        raise ValueError("Upload cache must belong to this run")
    try:
        entries = artifact_entries(directory) if (directory / LAYOUT_FILE).exists() else None
        with upload_view(directory, entries) as view:
            result = invoke(
                ["push-run", "miles", str(view)],
                capture_output=True,
                text=True,
                timeout=1800,
                # The ordinary upload path uses one commit. An opted-in
                # hardlink view changes only Hub paths, never original bytes.
                env={**os.environ, "HF_XET_CACHE": str(upload_cache), "HF_HUB_DISABLE_XET": "1"},
            )
    except subprocess.TimeoutExpired as error:
        (directory / log_name).write_text((error.stdout or "") + (error.stderr or ""))
        raise
    finally:
        if upload_cache.is_dir() and not upload_cache.is_symlink():
            shutil.rmtree(upload_cache)
    (directory / log_name).write_text(result.stdout + result.stderr)
    result.check_returncode()
    urls = re.findall(r"https://huggingface\.co/datasets/[^\s]+/commit/[0-9a-f]{40}", result.stdout + result.stderr)
    if not urls:
        raise RuntimeError("Upload has no immutable receipt; retain every local trace")
    return urls[-1]


def verify_uploaded(directory, receipt, entries):
    manifest = directory / VERIFICATION_REQUEST
    _atomic_bytes(manifest, (json.dumps(entries, indent=2) + "\n").encode())
    result = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--with",
            "huggingface_hub==2.2.0",
            "python",
            "-m",
            "experiments.tcs_async_rl.hf_artifacts",
            "--directory",
            str(directory),
            "--commit-url",
            receipt,
            "--manifest",
            str(manifest),
        ],
        capture_output=True,
        text=True,
        # Complete-run metadata can require a rate-limit reset before immutable
        # verification. The reader honors bounded Retry-After delays.
        timeout=600,
    )
    (directory / VERIFICATION_LOG).write_text(result.stdout + result.stderr)
    result.check_returncode()


def artifact_entries(directory, *, log_name="final-upload.log"):
    """Hash frozen evidence while excluding this verifier's mutable receipts."""
    owned = {VERIFICATION_REQUEST, VERIFICATION_LOG, PUBLICATION_RECEIPT, log_name}
    excluded_dirs = {"cache", ".cache", "ray", "__pycache__", "archive-readbacks", "gcs-stages", "gcs-receipts"}
    excluded_suffixes = {".pt", ".pth", ".bin", ".safetensors", ".tar", ".sqsh", ".lock", ".partial", ".tmp"}
    entries = {}
    for path in directory.rglob("*"):
        relative = path.relative_to(directory)
        if not path.is_file() or path.is_symlink() or str(relative) in owned:
            continue
        if any(part in excluded_dirs or "checkpoint" in part for part in relative.parts[:-1]):
            continue
        if path.suffix in excluded_suffixes:
            continue
        entries[str(relative)] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    for name, target in archive_paths(directory, entries).items():
        if target != name:
            entries[name]["archive_path"] = target
    return entries


def gcs_result_entries(directory, log_name):
    """Keep generic CLI option listings local for both training and evaluation."""
    entries = artifact_entries(directory, log_name=log_name)
    entries.pop("training-help.log", None)
    return entries


def archive_snapshot(directory, *, log_name="final-upload.log", invoke=invoke_upload, verify=verify_uploaded):
    """Upload and verify one frozen snapshot without deleting any source file."""
    from experiments.tcs_async_rl.gcs_run_archive import enabled, snapshot

    if enabled(directory):
        publication = snapshot(directory, gcs_result_entries(directory, log_name), stage="results")
        result = {"gcs_receipt": publication["receipt"], "verified_files": publication["restored_file_count"],
                  "verified_bytes": publication["restored_file_bytes"], "verified": True}
        _atomic_bytes(directory / PUBLICATION_RECEIPT, (json.dumps(result, indent=2) + "\n").encode())
        return result
    entries = artifact_entries(directory, log_name=log_name)
    receipt = upload_run(directory, log_name=log_name, invoke=invoke)
    verify(directory, receipt, entries)
    result = {"commit_url": receipt, "verified_files": len(entries),
              "verified_bytes": sum(value["bytes"] for value in entries.values()), "verified": True}
    _atomic_bytes(directory / PUBLICATION_RECEIPT, (json.dumps(result, indent=2) + "\n").encode())
    return result


def archive_chunks(directory, *, invoke=invoke_upload, verify=verify_uploaded):
    paths = trace_paths(directory)
    if not paths:
        return None
    entries = {str(p.relative_to(directory)): {"sha256": file_sha256(p), "bytes": p.stat().st_size} for p in paths}
    for name, target in archive_paths(directory, entries).items():
        if target != name:
            entries[name]["archive_path"] = target
    from experiments.tcs_async_rl.gcs_run_archive import enabled, snapshot

    gcs = enabled(directory)
    if gcs:
        publication = snapshot(directory, entries, stage="graded")
        receipt = publication["receipt"]
    else:
        receipt = upload_run(directory, log_name="incremental-upload.log", invoke=invoke)
        verify(directory, receipt, entries)
    index = read_index(directory)
    for name, entry in entries.items():
        index[name] = {**entry, "gcs_receipt" if gcs else "hf_commit_url": receipt}
    _atomic_bytes(directory / "archive-index.json", (json.dumps(index, indent=2) + "\n").encode())
    for path in paths:
        if file_sha256(path) == entries[str(path.relative_to(directory))]["sha256"]:
            path.unlink()
    return receipt


def exclusion_file(directory):
    index = read_index(directory)
    paths = []
    for name in index:
        relative = Path(name)
        if relative.parts[0] not in TRACE_DIRECTORIES or ".." in relative.parts or relative.is_absolute():
            raise ValueError("Archive index contains an invalid relative path")
        paths.append("/" + name)
    output = directory / "archived-traces.exclude"
    output.write_text("\n".join(paths) + "\n")
    return output


def copy_trace_batch(remote_directory, directory):
    """Stage 64 MiB, or one larger atomic trace, retaining one GiB VM margin."""
    code = (
        "import json; from pathlib import Path; "
        f"root=Path({str(remote_directory)!r}); "
        "print(json.dumps([(str(p.relative_to(root)),p.stat().st_size) "
        f"for folder in {TRACE_DIRECTORIES!r} "
        "for p in (root/folder).rglob('*.gz') if p.is_file() and not p.is_symlink()]))"
    )
    result = subprocess.run(
        ["ssh", "amd", "python3 -c " + shlex.quote(code)], capture_output=True, text=True, check=True, timeout=60
    )
    archived = read_index(directory)
    local = {str(p.relative_to(directory)): p.stat().st_size for p in trace_paths(directory)}
    pending = [(name, size) for name, size in json.loads(result.stdout) if name not in archived and name not in local]
    free = shutil.disk_usage(directory).free
    allowance = max(0, min(TRACE_BATCH_BYTES - sum(local.values()), free - VM_RESERVE_BYTES))
    selected, total = [], 0
    for name, size in sorted(pending, key=lambda x: (not x[0].endswith(".jsonl.gz"), x[0])):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.parts[0] not in TRACE_DIRECTORIES:
            raise ValueError("Remote trace escaped its run directory")
        # Larger optimizer batches can produce an atomic file over 64 MiB.
        # Stage it alone, with the same free-space reserve, then archive it.
        if not local and not selected and size > TRACE_BATCH_BYTES and size <= free - VM_RESERVE_BYTES:
            selected.append(name)
            total = size
            break
        if total + size <= allowance:
            selected.append(name)
            total += size
    if pending and not selected and not local:
        raise RuntimeError(
            f"Trace transfer deferred: free_bytes={free}, reserve_bytes={VM_RESERVE_BYTES}, "
            f"pending_files={len(pending)}. AMD originals and unarchived VM files remain intact."
        )
    listing = directory / "trace-transfer.list"
    listing.write_text("\n".join(selected) + "\n")
    if selected:
        subprocess.run(
            ["rsync", "-a", "--files-from", str(listing), f"amd:{remote_directory}/", f"{directory}/"],
            check=True,
            timeout=180,
        )
    return len(pending) - len(selected)
