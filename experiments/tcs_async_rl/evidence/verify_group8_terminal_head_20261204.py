"""Check every evicted trace at the final immutable snapshot, with no writes to Hub."""

import collections
import datetime
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi

from experiments.tcs_async_rl.archive_layout import stored_path
from experiments.tcs_async_rl.hf_artifacts import fetch_remote_files


def main():
    directory = Path("/home/ubuntu/.cache/miles/tcs-async-rl/runs/easy-medium-group8-v3")
    complete = json.loads((directory / "terminal-archive-repair-complete.json").read_text())
    publication = complete["archive"]
    revision = publication["commit_url"].rsplit("/", 1)[1]
    local_receipt = json.loads((directory / "archive-readbacks" / f"{revision}.json").read_text())
    verified_local = {entry["path"]: entry for entry in local_receipt["verified"]}
    prefix = f"miles/{directory.name}/"
    index_bytes = (directory / "archive-index.json").read_bytes()
    assert verified_local[prefix + "archive-index.json"]["sha256"] == hashlib.sha256(index_bytes).hexdigest()
    index = json.loads(index_bytes)
    entries = {prefix + stored_path(name, entry): entry for name, entry in index.items()}
    api = HfApi()
    remote = {item.path: item for item in fetch_remote_files(
        api, "3N3G/internalization-runs", revision, list(entries), prefix=prefix.rstrip("/"),
    )}
    git_entries = collections.defaultdict(list)
    for path, entry in entries.items():
        item = remote[path]
        assert item.size == entry["bytes"], path
        if item.lfs is not None:
            assert item.lfs.sha256 == entry["sha256"], path
        else:
            old_revision = entry["hf_commit_url"].rsplit("/", 1)[1]
            git_entries[old_revision].append(path)
    for old_revision, paths in git_entries.items():
        previous = fetch_remote_files(api, "3N3G/internalization-runs", old_revision, paths,
                                      prefix=prefix.rstrip("/"))
        assert {item.path for item in previous} == set(paths)
        for item in previous:
            assert remote[item.path].blob_id == item.blob_id, item.path
    original_local = {entry["path"].removeprefix(prefix): entry for entry in local_receipt["verified"]}
    # The final verifier lists remote paths, so recover the original key for
    # sharded metadata from its one-to-one layout mapping.
    expected = json.loads((directory / "artifact-verification-request.json").read_text())
    assert len(original_local) == len(expected) == publication["verified_files"]
    union = {**index, **expected}
    result = {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(), "job_id": "586789",
              "commit_url": publication["commit_url"], "verified": True,
              "local_snapshot_files": publication["verified_files"],
              "evicted_trace_files_verified_at_final_revision": len(index),
              "all_original_paths": len(union), "all_original_bytes": sum(v["bytes"] for v in union.values()),
              "sharded_trace_files": sum("archive_path" in entry for entry in index.values()),
              "git_blob_receipts": sum(len(paths) for paths in git_entries.values()),
              "verification": "Immutable LFS SHA256 or unchanged Git blob against its prior pre-eviction receipt. No full-byte re-download claim.",
              "new_provider_calls": 0, "new_gpu_submissions": 0, "remote_deletions": 0}
    (directory / "terminal-full-archive-verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
