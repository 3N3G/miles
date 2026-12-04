"""Feed bounded terminal trace batches to the existing, sole archive writer.

This read-only AMD transfer never writes the live archive index, invokes an
upload, changes a GPU job, overwrites a local file, or evicts an original.
The existing supervisor still verifies immutable hashes before local eviction.
"""

import datetime
import json
import os
import shutil
import time
from pathlib import Path

from experiments.tcs_async_rl import rl_archive
from experiments.tcs_async_rl.watch_group import remote_state


def main():
    directory = Path("/home/ubuntu/.cache/miles/tcs-async-rl/runs/easy-medium-group8-v3")
    remote = Path("/work1/aviralkumar/geney/tcs-async-rl/runs/easy-medium-group8-v3")
    staging = directory.parent / ".group8-terminal-prefetch"
    receipt = json.loads((directory / "submission.json").read_text())
    assert receipt["job_id"] == "586789"
    assert receipt["session_uuid"] == "01a1ed24-1032-7731-910b-824f484f5f71"
    assert remote_state(receipt["job_id"])["state"] == "COMPLETED"
    staging.mkdir(exist_ok=True)
    # This override affects this isolated transport process only. The running
    # archive writer and the submitted experiment configuration stay unchanged.
    rl_archive.TRACE_BATCH_BYTES = 128 * 2**20
    awaiting = set()
    changed = time.monotonic()
    while True:
        state = json.loads((directory / "handoff-state.json").read_text())
        if state["phase"] == "finished":
            return
        index = rl_archive.read_index(directory)
        pending = awaiting - index.keys()
        if pending:
            if time.monotonic() - changed > 900:
                raise RuntimeError("Archive acknowledgement stalled; keep AMD originals and staging")
            time.sleep(10)
            continue
        if shutil.disk_usage(directory).free < 5 * 2**30 + 256 * 2**20:
            time.sleep(10)
            continue
        # This is a derived selection snapshot in a private transport directory.
        # Only the original supervisor writes the authoritative archive index.
        (staging / "archive-index.json").write_text(json.dumps(index) + "\n")
        remaining = rl_archive.copy_trace_batch(remote, staging)
        paths = rl_archive.trace_paths(staging)
        awaiting = set()
        transferred_bytes = 0
        for source in paths:
            relative = source.relative_to(staging)
            name = str(relative)
            current = rl_archive.read_index(directory)
            if name in current:
                # Only this extra staged copy is removed. The index already
                # records the archive writer's immutable hash verification.
                assert rl_archive.file_sha256(source) == current[name]["sha256"]
                source.unlink()
                continue
            destination = directory / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            assert not destination.parent.is_symlink()
            size = source.stat().st_size
            try:
                os.link(source, destination)
                transferred_bytes += size
            except FileExistsError:
                # A simultaneous normal transfer owns its existing destination.
                pass
            source.unlink()
            awaiting.add(name)
        changed = time.monotonic()
        print(json.dumps({"at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                          "prefetched_files": len(awaiting), "prefetched_bytes": transferred_bytes,
                          "remote_remaining_at_selection": remaining,
                          "archive_writer_unchanged": True}), flush=True)
        if not paths and not remaining:
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
