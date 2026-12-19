"""Run fixed scorer controls and submit a frozen zero-update strategy screen."""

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
from experiments.tcs_async_rl.strategy_checkpoint import check_match, read, verify_source

REPO = Path("/home/ubuntu/miles")
BUNDLE = BASE / "strategy-20261213/strategy-screen-v1.json"


def verify(frozen, config_path, run, *, after):
    if Path(__file__).resolve().parents[2] != frozen:
        raise ValueError("Invoke from the frozen strategy screen checkout")
    source = subprocess.check_output(["git", "-C", str(frozen), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(frozen), "status", "--porcelain", "-uno"]):
        raise ValueError("Local source changed")
    config, training = load_configs(frozen / config_path)
    validate_judge_qualification(config, (frozen / config_path).parent)
    rows, identity = read_bundle(
        BUNDLE, expected_sha256=config["dataset_sha256"], training=training, contract=config["dataset_contract"]
    )
    manifest = json.loads((frozen / config_path.parent / "evidence/strategy_panels_20261213.json").read_text())
    if (
        config["scope"]["optimizer_updates"] != 0
        or config["execution"] != "checkpoint_screen"
        or not config["evaluation_only"]
        or bool(config.get("resume")) != after
        or config["scope"]["heldout_reads"] != 0
        or config["scope"]["maximum_gpu_hours"] != 16
        or config["overrides"]["n_samples_per_eval_prompt"] != 8
        or len(rows) != 80
        or identity != manifest["bundles"]["screen"]["question_set_key"]
        or config["artifact_archive"]["run_id"] != run.name
    ):
        raise ValueError("Only the planned strategy screen is allowed")
    if after:
        audit = read(frozen / config_path.parent / "evidence/strategy_terminal_20261219.json")
        baseline = BASE / "runs/strategy-before-bedrock-v1"
        check_match(config, read(baseline / "approved-config.json"), audit)
        if file_sha256(baseline / "input.json") != config["dataset_sha256"]:
            raise ValueError("Baseline input differs")
        verify_source(BASE / "runs" / audit["run"], audit)
    run.mkdir(parents=True, exist_ok=True)
    if not (run / "input.json").exists():
        shutil.copy2(BUNDLE, run / "input.json")
    if file_sha256(run / "input.json") != config["dataset_sha256"]:
        raise ValueError("Local input changed")
    if not (run / "approved-config.json").exists():
        save(run / "approved-config.json", config)
    if json.loads((run / "approved-config.json").read_text()) != config:
        raise ValueError("Local configuration changed")
    return source, config, manifest, rows, identity


def main(action, *, after=False):
    phase = "after" if after else "before"
    name = f"strategy-{phase}-bedrock-v1"
    run = BASE / "runs" / name
    frozen = BASE / "checkouts" / name
    remote_dir = WORK / "runs" / name
    checkout = WORK / "checkouts" / name
    config_path = Path(f"experiments/tcs_async_rl/checkpoint_screen_strategy_{phase}_bedrock_v1.json")
    source, config, manifest, rows, identity = verify(frozen, config_path, run, after=after)

    def service(role, module, args, job=None):
        return start_owned(
            run, role, "experiments.tcs_async_rl." + module, args, job_id=job, frozen=frozen, source=source
        )

    port = urlsplit(config["overrides"]["rm_url"]).port
    if after and not (run / "submission.json").exists():
        require_vm_startup_space(run)
    if action == "controls" and (run / "submission.json").exists():
        raise ValueError("Refuse repeated controls on a submitted screen")
    owner = service(
        "scorer",
        "reward_service",
        [
            "--input-file",
            run / "input.json",
            "--directory",
            run / "judging",
            "--config",
            frozen / config_path.parent / config["judge_config"],
            "--port",
            port,
            "--gcs-run-id",
            name,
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
    save(run / "reward-service-process.json", {**owner, "health": health})
    selection = {
        "seed": manifest["screen_seed"],
        "questions": manifest["screen_controls"],
        "rule": "Two validation and two fit questions",
    }
    if action == "controls":
        lookup = {question_key(row): row for row in rows}
        save(run / "control-selection.json", selection)
        checks = check_controls([lookup[k] for k in selection["questions"]], run, port, selection, True)
        save(run / "control-acceptance.json", checks)
        return checks
    checks = json.loads((run / "control-acceptance.json").read_text())
    if checks["selection"] != selection or checks["checks"] != 12 or checks["blocking_failures"]:
        raise ValueError("Control gate failed")
    if checks["reference_warnings"]:
        audit = json.loads((run / "reference-control-audit.json").read_text())
        if audit["reference_warnings"] != checks["reference_warnings"] or audit["judge_prompt_changed"] is not False:
            raise ValueError("Review the exact reference warnings first")
    receipt_path = run / "submission.json"
    if not receipt_path.exists():
        require_vm_startup_space(run)
        remote(["mkdir", "-p", remote_dir])
        try:
            result = remote(
                [
                    "env",
                    f"PYTHONPATH={checkout}",
                    config["host_python"],
                    "-m",
                    "experiments.tcs_async_rl.rl_submission",
                    "--config",
                    checkout / config_path,
                    "--run-dir",
                    remote_dir,
                    "--work-dir",
                    WORK,
                    "--expected-commit",
                    source,
                ],
                timeout=120,
            )
        except subprocess.CalledProcessError as error:
            (run / "remote-submission.stderr").write_text(error.stderr)
            raise
        (run / "remote-submission.stdout").write_text(result.stdout)
        receipt = {
            **json.loads(result.stdout.strip().splitlines()[-1]),
            "session_uuid": SESSION,
            "source_commit": source,
            "remote_run_dir": str(remote_dir),
            "checkout": str(checkout),
            "config": str(config_path),
        }
        save(receipt_path, receipt)
        record(
            REPO,
            {
                "job_id": receipt["job_id"],
                "status": "SUBMITTED",
                "phase": "strategy_final_screen" if after else "strategy_baseline",
                "resume": config.get("resume"),
                "source_commit": source,
                "config": str(config_path),
                "questions": 80,
                "planned_answers": 640,
                "optimizer_updates": 0,
            },
            summary=f"Submitted strategy {'final screen' if after else 'baseline'} {receipt['job_id']}",
            next_action=(
                "Verify the restored policy, 640 answers, zero updates and archives. Complete the paired strategy audit."
                if after
                else "Verify 640 answers, zero updates and GCS restores before training."
            ),
        )
    receipt = json.loads(receipt_path.read_text())
    if receipt["session_uuid"] != SESSION or receipt["source_commit"] != source:
        raise ValueError("Foreign submission")
    job = receipt["job_id"]
    save(
        run / "thread-notification-config.json",
        {
            "job_id": job,
            "session_uuid": SESSION,
            "thread_id": SESSION,
            "completion_enabled": True,
            "kind": f"strategy_{phase}",
        },
    )
    save(
        run / "matched-review-handoff.json",
        {
            "plan": str(REPO / config_path.parent / "PLAN_STRATEGY_EFFICIENCY_20261213.md"),
            "manifest": str(REPO / config_path.parent / "evidence/strategy_panels_20261213.json"),
            "screen": name,
            "resume": config.get("resume"),
            "baseline": "strategy-before-bedrock-v1",
            "training": "rl_strategy_bedrock_v1.json",
            "order": (
                "User accepted the shorter run. Compare only the verified failure checkpoint with the original model."
                if after
                else "Baseline, one training allocation, then the final screen. No continuation or benchmark retest."
            ),
            "storage": "Check VM and AMD reserves first. Only verified duplicate rollouts within the approved scope. Preserve every checkpoint.",
        },
    )
    service(
        "tunnel",
        "reward_tunnel",
        ["--job-id", job, "--config", frozen / config_path, "--run-dir", run, "--input-file", run / "input.json"],
        job,
    )
    service(
        "supervisor",
        "supervise_screen",
        [
            "--config",
            frozen / config_path,
            "--directory",
            run,
            "--remote-directory",
            remote_dir,
            "--checkout",
            checkout,
            "--state-repo",
            REPO,
            "--session-uuid",
            SESSION,
        ],
        job,
    )
    service("completion", "completion_wake", ["--directory", run], job)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["controls", "submit"])
    parser.add_argument("--after", action="store_true", help="Use the reviewed failure checkpoint after full restores")
    args = parser.parse_args()
    print(json.dumps(main(args.action, after=args.after)))
