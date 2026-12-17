"""Run fixed scorer controls and submit only the zero-update strategy baseline."""

import argparse
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.auto_rl import remote, save
from experiments.tcs_async_rl.heldout_controls import check_controls
from experiments.tcs_async_rl.heldout_submit import BASE, SESSION, WORK, start_owned
from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rl_archive import require_vm_startup_space
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.rl_inputs import read_bundle
from experiments.tcs_async_rl.rl_job_state import record
from experiments.tcs_async_rl.rl_smoke import validate_judge_qualification

NAME = "strategy-before-bedrock-v1"
RUN = BASE / "runs" / NAME
FROZEN = BASE / "checkouts" / NAME
REMOTE = WORK / "runs" / NAME
CHECKOUT = WORK / "checkouts" / NAME
REPO = Path("/home/ubuntu/miles")
CONFIG = Path("experiments/tcs_async_rl/checkpoint_screen_strategy_before_bedrock_v1.json")
BUNDLE = BASE / "strategy-20261213/strategy-screen-v1.json"


def verify():
    if Path(__file__).resolve().parents[2] != FROZEN:
        raise ValueError("Invoke from the frozen baseline checkout")
    source = subprocess.check_output(["git", "-C", str(FROZEN), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(FROZEN), "status", "--porcelain", "-uno"]):
        raise ValueError("Local source changed")
    config, training = load_configs(FROZEN / CONFIG)
    validate_judge_qualification(config, (FROZEN / CONFIG).parent)
    rows, identity = read_bundle(
        BUNDLE, expected_sha256=config["dataset_sha256"], training=training, contract=config["dataset_contract"]
    )
    manifest = json.loads((FROZEN / CONFIG.parent / "evidence/strategy_panels_20261213.json").read_text())
    if (
        config["scope"]["optimizer_updates"] != 0
        or config["execution"] != "checkpoint_screen"
        or config.get("resume")
        or config["scope"]["heldout_reads"] != 0
        or config["scope"]["maximum_gpu_hours"] != 16
        or config["overrides"]["n_samples_per_eval_prompt"] != 8
        or len(rows) != 80
        or identity != manifest["bundles"]["screen"]["question_set_key"]
        or config["artifact_archive"]["run_id"] != NAME
    ):
        raise ValueError("Only the original-weight strategy screen is allowed")
    RUN.mkdir(parents=True, exist_ok=True)
    if not (RUN / "input.json").exists():
        shutil.copy2(BUNDLE, RUN / "input.json")
    if file_sha256(RUN / "input.json") != config["dataset_sha256"]:
        raise ValueError("Local input changed")
    if not (RUN / "approved-config.json").exists():
        save(RUN / "approved-config.json", config)
    if json.loads((RUN / "approved-config.json").read_text()) != config:
        raise ValueError("Local configuration changed")
    return source, config, manifest, rows, identity


def main(action):
    source, config, manifest, rows, identity = verify()

    def service(role, module, args, job=None):
        return start_owned(
            RUN, role, "experiments.tcs_async_rl." + module, args, job_id=job, frozen=FROZEN, source=source
        )

    port = urlsplit(config["overrides"]["rm_url"]).port
    if action == "controls" and (RUN / "submission.json").exists():
        raise ValueError("Refuse repeated controls on a submitted screen")
    owner = service(
        "scorer",
        "reward_service",
        [
            "--input-file",
            RUN / "input.json",
            "--directory",
            RUN / "judging",
            "--config",
            FROZEN / CONFIG.parent / config["judge_config"],
            "--port",
            port,
            "--gcs-run-id",
            NAME,
        ],
    )
    deadline = time.monotonic() + 60
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                health = json.load(response)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)
    if health != {
        "ready": True,
        "protocol_version": 4,
        "question_key": identity,
        "model": "gpt-6-luna",
        "reasoning_effort": "high",
    }:
        raise ValueError("Wrong scorer or input")
    save(RUN / "reward-service-process.json", {**owner, "health": health})
    selection = {
        "seed": manifest["screen_seed"],
        "questions": manifest["screen_controls"],
        "rule": "Two validation and two fit questions",
    }
    if action == "controls":
        lookup = {question_key(row): row for row in rows}
        save(RUN / "control-selection.json", selection)
        checks = check_controls([lookup[k] for k in selection["questions"]], RUN, port, selection, True)
        save(RUN / "control-acceptance.json", checks)
        return checks
    checks = json.loads((RUN / "control-acceptance.json").read_text())
    if checks["selection"] != selection or checks["checks"] != 12 or checks["blocking_failures"]:
        raise ValueError("Control gate failed")
    if checks["reference_warnings"]:
        audit = json.loads((RUN / "reference-control-audit.json").read_text())
        if audit["reference_warnings"] != checks["reference_warnings"] or audit["judge_prompt_changed"] is not False:
            raise ValueError("Review the exact reference warnings first")
    receipt_path = RUN / "submission.json"
    if not receipt_path.exists():
        require_vm_startup_space(RUN)
        remote(["mkdir", "-p", REMOTE])
        try:
            result = remote(
                [
                    "env",
                    f"PYTHONPATH={CHECKOUT}",
                    config["host_python"],
                    "-m",
                    "experiments.tcs_async_rl.rl_submission",
                    "--config",
                    CHECKOUT / CONFIG,
                    "--run-dir",
                    REMOTE,
                    "--work-dir",
                    WORK,
                    "--expected-commit",
                    source,
                ],
                timeout=120,
            )
        except subprocess.CalledProcessError as error:
            (RUN / "remote-submission.stderr").write_text(error.stderr)
            raise
        (RUN / "remote-submission.stdout").write_text(result.stdout)
        receipt = {
            **json.loads(result.stdout.strip().splitlines()[-1]),
            "session_uuid": SESSION,
            "source_commit": source,
            "remote_run_dir": str(REMOTE),
            "checkout": str(CHECKOUT),
            "config": str(CONFIG),
        }
        save(receipt_path, receipt)
        record(
            REPO,
            {
                "job_id": receipt["job_id"],
                "status": "SUBMITTED",
                "phase": "strategy_baseline",
                "source_commit": source,
                "config": str(CONFIG),
                "questions": 80,
                "planned_answers": 640,
                "optimizer_updates": 0,
            },
            summary=f"Submitted original 4B strategy baseline {receipt['job_id']}",
            next_action="Verify 640 answers, zero updates and GCS restores before training.",
        )
    receipt = json.loads(receipt_path.read_text())
    if receipt["session_uuid"] != SESSION or receipt["source_commit"] != source:
        raise ValueError("Foreign submission")
    job = receipt["job_id"]
    save(
        RUN / "thread-notification-config.json",
        {
            "job_id": job,
            "session_uuid": SESSION,
            "thread_id": SESSION,
            "completion_enabled": True,
            "kind": "strategy_before",
        },
    )
    save(
        RUN / "matched-review-handoff.json",
        {
            "plan": str(REPO / CONFIG.parent / "PLAN_STRATEGY_EFFICIENCY_20261213.md"),
            "manifest": str(REPO / CONFIG.parent / "evidence/strategy_panels_20261213.json"),
            "screen": NAME,
            "training": "rl_strategy_bedrock_v1.json",
            "order": "Baseline, one 12-hour training allocation, final screen from actual verified checkpoint. No continuation or benchmark retest.",
            "storage": "Check VM and AMD reserves first. Only verified duplicate rollouts within the approved scope. Preserve every checkpoint.",
        },
    )
    service(
        "tunnel",
        "reward_tunnel",
        ["--job-id", job, "--config", FROZEN / CONFIG, "--run-dir", RUN, "--input-file", RUN / "input.json"],
        job,
    )
    service(
        "supervisor",
        "supervise_screen",
        [
            "--config",
            FROZEN / CONFIG,
            "--directory",
            RUN,
            "--remote-directory",
            REMOTE,
            "--checkout",
            CHECKOUT,
            "--state-repo",
            REPO,
            "--session-uuid",
            SESSION,
        ],
        job,
    )
    service("completion", "completion_wake", ["--directory", RUN], job)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["controls", "submit"])
    print(json.dumps(main(parser.parse_args().action)))
