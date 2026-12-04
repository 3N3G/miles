"""Resume one owned terminal archive, without starting helpers or changing GPU jobs."""

import argparse
import datetime
import fcntl
import json
import subprocess
import time
from pathlib import Path

from experiments.tcs_async_rl import rl_archive
from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.auto_rl import save
from experiments.tcs_async_rl.watch_group import ACTIVE, remote_state
from experiments.tcs_async_rl.watch_rl import finish


def finalize(directory, repo, session_uuid):
    receipt = json.loads((directory / "submission.json").read_text())
    if receipt["session_uuid"] != session_uuid:
        raise ValueError("Terminal archive belongs to another session")
    config_path = repo / receipt["config"]
    config, _ = load_configs(config_path)
    if config != json.loads((directory / "approved-config.json").read_text()):
        raise ValueError("Used experiment configuration changed")
    if not (directory / "archive-layout.json").exists():
        raise ValueError("Expected the recorded archive-layout repair")
    # This is a transport bound, not a model sampling or training setting.
    rl_archive.TRACE_BATCH_BYTES = 128 * 2**20
    with (directory / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            scheduler = remote_state(receipt["job_id"])
            if scheduler["state"] in ACTIVE | {"UNKNOWN"}:
                raise ValueError("Archive-only recovery requires a verified terminal scheduler state")
            try:
                finish(
                    job_id=receipt["job_id"], config_path=config_path, directory=directory,
                    remote_directory=Path(receipt["remote_run_dir"]), checkout=Path(receipt["checkout"]),
                    scheduler=scheduler, state_repo=repo,
                )
                publication = rl_archive.archive_snapshot(directory)
                result = {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                          "job_id": receipt["job_id"], "scheduler": scheduler,
                          "session_uuid": session_uuid, "archive": publication,
                          "new_gpu_submissions": 0, "new_inference_or_judge_calls": 0}
                save(directory / "terminal-archive-repair-complete.json", result)
                print(json.dumps(result), flush=True)
                return
            except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as error:
                save(directory / "terminal-archive-repair-retry.json", {
                    "at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                    "job_id": receipt["job_id"], "scheduler": scheduler,
                    "error_type": type(error).__name__, "reason": str(error),
                })
                time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--session-uuid", required=True)
    args = parser.parse_args()
    finalize(args.directory, args.repo, args.session_uuid)
