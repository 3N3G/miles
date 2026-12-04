"""Verify uploaded artifacts against immutable Hub hashes before VM eviction."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from experiments.tcs_async_rl.archive_layout import stored_path


def fetch_remote_files(api, repo, revision, paths, *, prefix, sleep=time.sleep):
    """Avoid hundreds of small metadata calls for a complete frozen run."""
    wanted = set(paths)
    for attempt in range(7):
        try:
            if len(paths) > 512:
                return [item for item in api.list_repo_tree(
                    repo, path_in_repo=prefix, recursive=True, repo_type="dataset", revision=revision,
                ) if item.path in wanted]
            result = []
            for start in range(0, len(paths), 128):
                result.extend(api.get_paths_info(repo, paths[start:start + 128],
                                                 repo_type="dataset", revision=revision))
            return result
        except Exception as error:
            response = getattr(error, "response", None)
            if response is None or response.status_code != 429 or attempt == 6:
                raise
            retry = response.headers.get("Retry-After", "10")
            delay = float(retry) if retry.replace(".", "", 1).isdigit() else 10
            sleep(min(60, max(1, delay)))
    raise RuntimeError("Unreachable metadata retry state")


def verify_files(directory, entries, remote_files, *, prefix=None):
    remote = {item.path: item for item in remote_files}
    prefix = prefix if prefix is not None else f"miles/{directory.name}/"
    checked = []
    for name, expected in entries.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Artifact escaped its run directory")
        path = directory / relative
        remote_path = prefix + stored_path(name, expected)
        item = remote.get(remote_path)
        if item is None or item.size != expected["bytes"] or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Uploaded artifact is missing or differs in size: {name}")
        sha = hashlib.sha256()
        blob = hashlib.sha1(f"blob {expected['bytes']}\0".encode())
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                sha.update(block)
                blob.update(block)
        if sha.hexdigest() != expected["sha256"]:
            raise ValueError(f"Local artifact changed after upload: {name}")
        if item.lfs is not None:
            if item.lfs.sha256 != expected["sha256"]:
                raise ValueError(f"Uploaded artifact SHA256 differs: {name}")
        elif item.blob_id != blob.hexdigest():
            raise ValueError(f"Uploaded artifact Git blob differs: {name}")
        checked.append({"path": remote_path, **expected})
    return checked


def main():
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--commit-url", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    match = re.fullmatch(r"https://huggingface\.co/datasets/([^/]+/[^/]+)/commit/([0-9a-f]{40})", args.commit_url)
    if match is None:
        raise ValueError("Verification requires an immutable dataset commit")
    repo, revision = match.groups()
    entries = json.loads(args.manifest.read_text())
    paths = [f"miles/{args.directory.name}/{stored_path(name, entry)}" for name, entry in entries.items()]
    api = HfApi()
    remote = fetch_remote_files(api, repo, revision, paths, prefix=f"miles/{args.directory.name}")
    checked = verify_files(args.directory, entries, remote)
    output = args.directory / "archive-readbacks" / f"{revision}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({"repo": repo, "revision": revision, "verified": checked}, indent=2) + "\n")
    print(json.dumps({"repo": repo, "revision": revision, "verified_files": len(checked)}))


if __name__ == "__main__":
    main()
