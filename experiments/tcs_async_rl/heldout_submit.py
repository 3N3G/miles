"""Launch only the two frozen, user-approved original/final held-out evaluations.

Run --controls first, then --submit. Existing receipts attach supervisors without
resubmitting. This helper never starts training or changes an existing GPU job.
"""

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.auto_rl import remote, save
from experiments.tcs_async_rl.heldout_controls import controls
from experiments.tcs_async_rl.rl_archive import require_vm_startup_space
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.rl_inputs import service_identity
from experiments.tcs_async_rl.rl_job_state import record

REPO = Path(__file__).resolve().parents[2]
BASE = Path("/home/ubuntu/.cache/miles/tcs-async-rl")
FROZEN = BASE / "checkouts/heldout120-evals-v1"
SOURCE = "92321935e1cac1e668e7f027f89dd7fc2d975f25"
SESSION = "01a1ed24-1032-7731-910b-824f484f5f71"
PYTHON = BASE / "judge-service-venv/bin/python"
WORK = Path("/work1/aviralkumar/geney/tcs-async-rl")
BUNDLE = BASE / "heldout-eval-20261205/heldout-120-bundle-v1.json"


def settings(phase):
    name = f"heldout120-4b-{phase}-v1"
    config_path = FROZEN / f"experiments/tcs_async_rl/checkpoint_screen_heldout120_{phase}_v1.json"
    config, _ = load_configs(config_path)
    if (config["scope"]["optimizer_updates"] != 0 or config["execution"] != "checkpoint_screen"
            or config["scope"]["prompt_count"] != 120 or config["overrides"]["n_samples_per_eval_prompt"] != 8
            or file_sha256(BUNDLE) != config["dataset_sha256"]):
        raise ValueError("Only the two frozen120-question zero-update evaluations are authorized here")
    return name, BASE / "runs" / name, WORK / "runs" / name, WORK / "checkouts" / name, config_path, config


def unit_pid(unit):
    result = subprocess.run(["systemctl", "--user", "show", unit, "--property=MainPID", "--value"],
                            capture_output=True, text=True)
    return int(result.stdout.strip() or "0")


def start_owned(directory, role, module, argv, *, job_id=None, unit_suffix="", frozen=FROZEN, source=SOURCE):
    unit = f"miles-{directory.name}-{role}{unit_suffix}.service"
    filename = {"scorer": "reward-service-process.json", "tunnel": "tunnel-controller-process.json",
                "supervisor": "screen-supervisor-process.json", "completion": "completion-observer-process.json"}[role]
    receipt = directory / filename
    pid = unit_pid(unit)
    if pid:
        if not receipt.exists():
            raise ValueError("An active unit has no matching ownership receipt")
        previous = json.loads(receipt.read_text())
        if previous["pid"] != pid or previous["session_uuid"] != SESSION or previous["source_commit"] != source:
            raise ValueError("Refuse to replace another process or session")
        return previous
    command = ["systemd-run", "--user", "--quiet", "--unit", unit,
               "--working-directory", str(frozen), "--property=Type=exec", "--property=KillMode=control-group",
               "--setenv=PATH=" + os.environ["PATH"],
               "--property=Restart=no", f"--property=StandardOutput=append:{directory / (role + '.log')}",
               f"--property=StandardError=append:{directory / (role + '.log')}",
               str(PYTHON), "-m", module, *map(str, argv)]
    subprocess.run(command, check=True)
    pid = unit_pid(unit)
    if not pid:
        raise RuntimeError("Owned service did not remain alive. Inspect its log before any retry.")
    value = {"unit": unit, "pid": pid, "session_uuid": SESSION, "source_commit": source}
    if job_id:
        value["job_id"] = job_id
    save(receipt, value)
    return value


def prepare_controls(phase):
    name, directory, _, _, config_path, config = settings(phase)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "approved-config.json").exists():
        if json.loads((directory / "approved-config.json").read_text()) != config:
            raise ValueError("Existing run configuration differs")
    else:
        save(directory / "approved-config.json", config)
    if not (directory / "input.json").exists():
        shutil.copy2(BUNDLE, directory / "input.json")
    if file_sha256(directory / "input.json") != config["dataset_sha256"]:
        raise ValueError("Local frozen input differs")
    port = 18521 if phase == "before" else 18522
    owner = start_owned(directory, "scorer", "experiments.tcs_async_rl.reward_service", [
        "--input-file", directory / "input.json", "--directory", directory / "judging",
        "--config", config_path.parent / config["judge_config"], "--port", port,
    ])
    expected = {"ready": True, "protocol_version": 4, "question_key": service_identity(BUNDLE),
                "model": "gpt-6-luna", "reasoning_effort": "high"}
    deadline = time.monotonic() + 60
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                actual = json.load(response)
            if actual != expected:
                raise ValueError("Scorer port belongs to a different frozen collection or judge")
            break
        except OSError:
            if time.monotonic() > deadline:
                raise RuntimeError("Scorer startup timed out") from None
            time.sleep(1)
    save(directory / "reward-service-process.json", {**owner, "health": actual})
    result = controls(input_file=directory / "input.json", directory=directory, port=port,
                      allow_reference_warnings=True)
    save(directory / "control-acceptance.json", result)
    return {"phase": phase, **result}


def submit(phase):
    name, directory, remote_run, checkout, config_path, config = settings(phase)
    checks = json.loads((directory / "control-acceptance.json").read_text())
    if checks["checks"] != 24 or checks.get("blocking_failures", checks["failures"]) != 0:
        raise ValueError("All frozen negative controls and scoring contracts must pass before GPU submission")
    warnings = checks.get("reference_warnings", [])
    if warnings:
        audit = json.loads((directory / "reference-control-audit.json").read_text())
        if audit.get("reference_warnings") != warnings or audit.get("judge_prompt_changed") is not False:
            raise ValueError("Every reference warning requires an exact preserved audit before submission")
    require_vm_startup_space(directory)
    receipt_path = directory / "submission.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["session_uuid"] != SESSION or receipt["source_commit"] != SOURCE:
            raise ValueError("Refuse an existing foreign submission")
    else:
        remote(["mkdir", "-p", remote_run])
        result = remote(["env", f"PYTHONPATH={checkout}", config["host_python"], "-m",
                         "experiments.tcs_async_rl.rl_submission", "--config",
                         checkout / config_path.relative_to(FROZEN), "--run-dir", remote_run,
                         "--work-dir", WORK, "--expected-commit", SOURCE], timeout=120)
        (directory / "remote-submission.stdout").write_text(result.stdout)
        (directory / "remote-submission.stderr").write_text(result.stderr)
        receipt = {**json.loads(result.stdout.strip().splitlines()[-1]), "session_uuid": SESSION,
                   "source_commit": SOURCE, "remote_run_dir": str(remote_run), "checkout": str(checkout),
                   "config": str(config_path.relative_to(FROZEN))}
        save(receipt_path, receipt)
        record(REPO, {"job_id": receipt["job_id"], "status": "SUBMITTED", "phase": "heldout_evaluation",
                      "source_commit": SOURCE, "config": receipt["config"], "optimizer_updates": 0,
                      "questions": 120, "planned_answers": 960},
               summary=f"Submitted approved {phase} held-out4B evaluation {receipt['job_id']}",
               next_action="Verify allocation and zero-update evaluation. The separate new RL request is deferred.")
    save(directory / "thread-notification-config.json", {
        "job_id": receipt["job_id"], "thread_id": SESSION, "session_uuid": SESSION, "completion_enabled": True,
    })
    save(directory / "matched-review-handoff.json", {
        "plan": str(REPO / "experiments/tcs_async_rl/PLAN_HELDOUT_4B_20261205.md"),
        "before": str(BASE / "runs/heldout120-4b-before-v1"),
        "after": str(BASE / "runs/heldout120-4b-after-v1"), "questions": 120, "answers_per_arm": 960,
        "bootstrap": "10000paired paper-cluster draws, stratified by conference, seed20261205",
        "new_rl_run": "Deferred by user until after evaluation. Do not submit training.",
        "warning": "The old12-question compare_screens module does not implement this120-question protocol.",
    })
    start_owned(directory, "tunnel", "experiments.tcs_async_rl.reward_tunnel", [
        "--job-id", receipt["job_id"], "--config", config_path, "--run-dir", directory,
        "--input-file", directory / "input.json"], job_id=receipt["job_id"])
    start_owned(directory, "supervisor", "experiments.tcs_async_rl.supervise_screen", [
        "--config", config_path, "--directory", directory, "--remote-directory", remote_run,
        "--checkout", checkout, "--state-repo", REPO, "--session-uuid", SESSION], job_id=receipt["job_id"])
    start_owned(directory, "completion", "experiments.tcs_async_rl.completion_wake", [
        "--directory", directory], job_id=receipt["job_id"])
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--controls", action="store_true")
    action.add_argument("--submit", action="store_true")
    cli = parser.parse_args()
    if cli.controls:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            for result in executor.map(prepare_controls, ("before", "after")):
                print(json.dumps(result), flush=True)
    else:
        for phase in ("before", "after"):
            print(json.dumps(submit(phase)), flush=True)
