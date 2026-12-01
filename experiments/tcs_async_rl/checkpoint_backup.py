"""Back up a closed checkpoint tree to a private Hub dataset without deleting it.

The receipt pins every file to immutable Hub hashes. Run on the storage host
through a CPU allocation. Local removal remains a separate authorized action.
"""

import argparse
import datetime
import json
import os
import re
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.hf_artifacts import verify_files
from experiments.tcs_async_rl.rl_artifacts import file_sha256


def manifest(checkpoint_root):
    if checkpoint_root.is_symlink() or not checkpoint_root.is_dir():
        raise ValueError("Expected a real checkpoint directory")
    tracker = checkpoint_root / "latest_checkpointed_iteration.txt"
    iteration = int(tracker.read_text().strip())
    selected = checkpoint_root / f"iter_{iteration:07d}"
    if not (selected / ".metadata").is_file() or not list(selected.glob("*.distcp")):
        raise ValueError("Tracked distributed checkpoint is incomplete")
    entries = {}
    for path in sorted(checkpoint_root.rglob("*")):
        relative = path.relative_to(checkpoint_root)
        if ".cache" in relative.parts:
            continue
        if path.is_symlink():
            raise ValueError("Checkpoint backup must not follow symlinks")
        if path.is_file():
            entries[str(relative)] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
    return iteration, entries


def backup(cli):
    # The Hub SDK is optional for CPU tests and ordinary experiment imports.
    from huggingface_hub import HfApi

    prefix = Path(cli.prefix)
    if prefix.is_absolute() or ".." in prefix.parts:
        raise ValueError("Hub checkpoint prefix must be relative")
    if cli.output.resolve() == cli.checkpoint_root.resolve() or cli.checkpoint_root.resolve() in cli.output.resolve().parents:
        raise ValueError("Backup receipts must stay outside the source tree")
    api = HfApi()
    if not api.repo_info(cli.repo, repo_type="dataset").private:
        raise ValueError("Checkpoint backups require a private dataset repository")
    cli.output.mkdir(parents=True, exist_ok=True)
    iteration, entries = manifest(cli.checkpoint_root)
    (cli.output / "manifest.json").write_text(json.dumps(entries, indent=2) + "\n")
    print(json.dumps({"phase": "upload", "iteration": iteration, "files": len(entries), "bytes": sum(x["bytes"] for x in entries.values())}), flush=True)
    with (cli.output / "upload.log").open("w") as log:
        subprocess.run(
            ["hf", "upload", cli.repo, str(cli.checkpoint_root), str(prefix), "--type", "dataset", "--exclude", ".cache/**", "--commit-message", f"Back up {prefix} before authorized local eviction"],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            env={**os.environ, "HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        )
    urls = re.findall(r"https://huggingface\.co/datasets/[^\s]+/commit/([0-9a-f]{40})", (cli.output / "upload.log").read_text())
    if not urls:
        raise RuntimeError("Upload has no immutable commit receipt")
    revision = urls[-1]
    paths = [f"{prefix}/{name}" for name in entries]
    remote = api.get_paths_info(cli.repo, paths, repo_type="dataset", revision=revision)
    checked = verify_files(cli.checkpoint_root, entries, remote, prefix=f"{prefix}/")
    receipt = {
        "at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "repo": cli.repo,
        "revision": revision,
        "prefix": str(prefix),
        "source_root": str(cli.checkpoint_root),
        "iteration": iteration,
        "verified": checked,
        "verified_files": len(checked),
        "verified_bytes": sum(x["bytes"] for x in checked),
        "local_files_deleted": False,
        "method": "Immutable Hub LFS SHA256 or Git blob hash, file size, and local SHA256 match",
    }
    (cli.output / "backup-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "verified"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", default="3N3G/internalization-runs")
    parser.add_argument("--prefix", required=True)
    backup(parser.parse_args())
