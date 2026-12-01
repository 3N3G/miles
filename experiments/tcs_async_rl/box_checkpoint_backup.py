"""Stream a closed AMD checkpoint to Box and compare every downloaded byte.

Uses the VM's existing rclone and SSH authentication. Never reads credential
files, stages a full checkpoint on the VM, or deletes a source checkpoint.
"""

import argparse
import datetime
import json
import os
import subprocess
from pathlib import Path

OPTIONS = [
    "--sftp-ssh",
    "ssh amd",
    "--sftp-disable-hashcheck",
    "--sftp-known-hosts-file",
    str(Path.home() / ".ssh/known_hosts"),
    "--transfers",
    "1",
    "--checkers",
    "1",
    "--multi-thread-streams",
    "0",
    "--buffer-size",
    "16M",
]


def inventory(remote):
    rows = json.loads(subprocess.check_output(["rclone", "lsjson", remote, "--recursive", "--files-only", "--no-mimetype", "--exclude", "/.cache/**", *OPTIONS], text=True))
    return {row["Path"]: {key: row[key] for key in ("Size", "ModTime")} for row in rows}


def validate_readback(report, expected):
    rows = report.splitlines()
    if len(rows) != len(expected) or any(not row.startswith("= ") for row in rows) or {row[2:] for row in rows} != set(expected):
        raise RuntimeError("Full readback lacks exactly one successful comparison per pinned file")


def backup(cli):
    cli.output.mkdir(exist_ok=False)
    source = f":sftp:{cli.source}"
    destination = cli.destination.rstrip("/")
    before = inventory(source)
    if not before or "latest_checkpointed_iteration.txt" not in before or not any(name.endswith("/.metadata") for name in before):
        raise ValueError("Expected a complete checkpoint tree including hidden distributed metadata")
    for name in before:
        if Path(name).is_absolute() or ".." in Path(name).parts or "\n" in name:
            raise ValueError("Unexpected checkpoint path")
    quota = json.loads(subprocess.check_output(["rclone", "about", destination.split(":", 1)[0] + ":", "--json"], text=True))
    size = sum(row["Size"] for row in before.values())
    if quota["free"] < size + 10 * 2**30:
        raise RuntimeError("Insufficient free Box capacity plus archive reserve")
    files = cli.output / "files.txt"
    files.write_text("\n".join(sorted(before)) + "\n")
    plan = {
        "source": str(cli.source),
        "destination": destination,
        "files": before,
        "bytes": size,
        "quota_before": quota,
        "session_uuid": cli.session_uuid,
        "pid": os.getpid(),
        "local_checkpoint_deleted": False,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True).strip(),
        "rclone_version": subprocess.check_output(["rclone", "version"], text=True).splitlines()[0],
    }
    (cli.output / "backup-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    for stage, arguments in (
        ("copy", ["copy", source, destination, "--immutable"]),
        ("readback", ["check", source, destination, "--download", "--one-way", "--combined", str(cli.output / "readback-files.txt")]),
    ):
        print(json.dumps({"phase": stage, "files": len(before), "bytes": size, "destination": destination}), flush=True)
        with (cli.output / f"{stage}.log").open("w") as log:
            subprocess.run(["rclone", *arguments, "--files-from-raw", str(files), "--stats", "30s", "--stats-one-line", "--stats-log-level", "NOTICE", "--log-level", "NOTICE", *OPTIONS], stdout=log, stderr=subprocess.STDOUT, check=True)
    validate_readback((cli.output / "readback-files.txt").read_text(), before)
    if inventory(source) != before:
        raise RuntimeError("Source checkpoint changed during backup")
    remote_files = json.loads(subprocess.check_output(["rclone", "lsjson", destination, "--recursive", "--files-only", "--hash", "--no-mimetype"], text=True))
    indexed = {row["Path"]: row for row in remote_files}
    if any(name not in indexed or indexed[name]["Size"] != row["Size"] for name, row in before.items()):
        raise RuntimeError("Verified Box file inventory is incomplete")
    receipt = {
        **plan,
        "at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "verified_files": len(before),
        "verified_bytes": size,
        "method": "Successful rclone check --download of every pinned source file; source inventory unchanged",
        "remote_file_hashes_and_ids": [indexed[name] for name in sorted(before)],
        "readback_verified": True,
    }
    path = cli.output / "backup-receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    subprocess.run(["rclone", "copyto", str(path), destination + "/_backup/backup-receipt.json", "--stats", "0"], check=True)
    print(json.dumps({key: value for key, value in receipt.items() if key not in ("files", "remote_file_hashes_and_ids")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session-uuid", required=True)
    backup(parser.parse_args())
