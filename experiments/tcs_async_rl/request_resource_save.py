"""Request an earlier owned save once, without restarting the live guard.

The timer carries a planned policy. Activate it only after its limit is crossed,
so the unchanged running guard retains its original stop-marker contract until
then. This never changes a GPU allocation or the frozen experiment recipe.
"""

import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.auto_rl import remote, save
from experiments.tcs_async_rl.resource_guard import (
    duration_seconds,
    operational_limits,
    resource_limits,
    stop_reason,
    validated_stop,
)
from experiments.tcs_async_rl.reward_tunnel import allocation
from experiments.tcs_async_rl.watch_group import remote_state


def request(cli):
    receipt = json.loads((cli.directory / "submission.json").read_text())
    if (receipt["job_id"] != cli.job_id or receipt["session_uuid"] != cli.session_uuid
            or Path(receipt["remote_run_dir"]) != cli.remote_directory):
        raise ValueError("Only request a save for this session's recorded allocation")
    if (cli.directory / "resource-stop-request.json").exists():
        return {"phase": "already_requested", "request": validated_stop(
            cli.directory, cli.config, cli.remote_directory)}
    config, training = load_configs(cli.config)
    policy = json.loads(cli.policy_file.read_text())
    limits = operational_limits(cli.directory, config, resource_limits(
        config, training, cli.config.parent, cli.remote_directory), policy=policy)
    state = remote_state(cli.job_id)
    if state["state"] != "RUNNING":
        return {"phase": "not_running", "scheduler": state}
    budget = (cli.directory / "judging/budget.jsonl").read_text().splitlines(keepends=True)
    observed = {
        "elapsed_seconds": duration_seconds(state["elapsed"]),
        "spent_reserved_usd": sum(json.loads(line)["usd_delta"] for line in budget if line.endswith("\n")),
        "free_bytes": int(remote(["df", "-B1", "--output=avail", cli.remote_directory]).stdout.splitlines()[-1]),
    }
    if "vm_free_bytes" in limits:
        observed["vm_free_bytes"] = shutil.disk_usage(cli.directory).free
    reason = stop_reason(limits, observed)
    if reason is None:
        raise ValueError("The planned earlier save limit has not been crossed")
    settings = subprocess.check_output(["ssh", "-G", "amd"], text=True)
    user = next(line.split(maxsplit=1)[1] for line in settings.splitlines() if line.startswith("user "))
    if allocation(cli.job_id, config["job_name"], user) is None:
        raise ValueError("The recorded owned allocation is no longer present")
    active = cli.directory / "operational-save-reserve.json"
    if active.exists() and json.loads(active.read_text()) != policy:
        raise ValueError("Do not overwrite another active save policy")
    request = {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(), "job_id": cli.job_id,
               "session_uuid": cli.session_uuid, "scheduler": state, "limits": limits,
               "observed": observed, "reason": reason,
               "approved_config_sha256": hashlib.sha256((cli.directory / "approved-config.json").read_bytes()).hexdigest()}
    save(active, policy)
    save(cli.directory / "resource-stop-intent.json", request)
    remote(["touch", cli.remote_directory / "checkpoint-request"])
    save(cli.directory / "resource-stop-request.json", request)
    return {"phase": "save_requested", "request": request}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "config", "policy-file", "remote-directory"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("job-id", "session-uuid"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    try:
        result = request(args)
    except Exception as error:
        save(args.directory / "operational-save-once-error.json", {
            "job_id": args.job_id, "error_type": type(error).__name__,
            "observed_at_utc": datetime.datetime.now(datetime.UTC).isoformat()})
        owner = json.loads((args.directory / "submission.json").read_text())
        if owner["job_id"] == args.job_id and owner["session_uuid"] == args.session_uuid:
            message = (
                f"Automatic checkpoint-protection failure for AMD job {args.job_id}. "
                f"Resume tcs-async-rl-recon from {args.directory}/submission.json and "
                "operational-save-once-error.json. The earlier-save request failed. "
                "Check the exact stop intent, active policy, marker and live scheduler state. "
                "Repair checkpoint protection within the approved allocation. "
                "Do not submit a duplicate GPU job or restart healthy services. "
                "The user authorized owning-thread failure notifications and supervision."
            )
            subprocess.run(["codex", "queue", "--thread", args.session_uuid,
                            "--message", message, "--resume"], check=True, timeout=30)
        raise
    save(args.directory / "operational-save-once-result.json", result)
    print(json.dumps(result))
