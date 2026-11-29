"""Finalize a completed toy trial after its foreground-supervised observer drains."""

import argparse
import json
import math
import shlex
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.gsm8k_results import paired_accuracy
from experiments.tcs_async_rl.native_metrics import read_native_metrics
from experiments.tcs_async_rl.rl_archive import archive_snapshot, read_index
from experiments.tcs_async_rl.rl_job_state import record
from experiments.tcs_async_rl.watch_group import remote_state


def inspect_source(remote_run):
    code = """import json
from pathlib import Path
root=Path(REMOTE_RUN)
tracker=root/'checkpoints/latest_checkpointed_iteration.txt'
iteration=int(tracker.read_text())
folder=root/'checkpoints'/f'iter_{iteration:07d}'
files={str(p.relative_to(folder)):p.stat().st_size for p in folder.rglob('*') if p.is_file()}
traces={str(p.relative_to(root)):p.stat().st_size for key in ('rollout_data','evaluations')
        for p in (root/key).rglob('*.gz') if p.is_file() and not p.is_symlink()}
print(json.dumps({'latest_iteration':iteration,'checkpoint_files':files,'traces':traces}))
""".replace("REMOTE_RUN", repr(remote_run))
    return json.loads(subprocess.check_output(
        ["ssh", "amd", "python3 -c " + shlex.quote(code)], text=True, timeout=60))


def check_source(source, index, updates):
    if source["latest_iteration"] != updates - 1:
        raise ValueError("Checkpoint tracker differs from the final optimizer boundary")
    if not any(name.endswith(".distcp") and size > 0 for name, size in source["checkpoint_files"].items()):
        raise ValueError("Missing nonempty distributed checkpoint")
    missing = {name: size for name, size in source["traces"].items()
               if name not in index or index[name]["bytes"] != size}
    if missing:
        raise ValueError(f"Remote traces lack immutable verified copies: {list(missing)[:5]}")
    return {"remote_trace_files": len(source["traces"]),
            "remote_trace_bytes": sum(source["traces"].values()),
            "all_source_traces_covered": True,
            "checkpoint_reload_test_performed": False}


def finalize(directory):
    submission = json.loads((directory / "submission.json").read_text())
    monitor = json.loads((directory / "monitor-complete.json").read_text())
    complete = json.loads((directory / "control-complete.json").read_text())
    scheduler = remote_state(submission["job_id"])
    if (scheduler["state"] != "COMPLETED" or scheduler["exit_code"] != "0:0"
            or monitor.get("remaining_trace_files") != 0 or complete["uninformative"]):
        raise ValueError("Require a completed, drained, informative trial")
    updates = complete["optimizer_updates"]
    source = inspect_source(submission["remote_run"])
    coverage = check_source(source, read_index(directory), updates)
    write_json(directory / "source-checkpoint-and-trace-inventory.json", source)
    native = read_native_metrics(directory, allow_pending=True, require_publication=True)
    if len(native) != updates or not all(math.isfinite(v) for row in native for v in row.values()
                                        if isinstance(v, (int, float))):
        raise ValueError("Native optimizer prefix is incomplete or nonfinite")
    result = subprocess.run([
        "uv", "run", "--no-project", "--with", "wandb==0.31.0", "python", "-m",
        "experiments.tcs_async_rl.gsm8k_verify_wandb", "--directory", str(directory),
    ], capture_output=True, text=True, timeout=180)
    (directory / "wandb-final-verification.log").write_text(result.stdout + result.stderr)
    result.check_returncode()
    wandb = json.loads((directory / "wandb-full-verification.json").read_text())
    if not wandb["passed"]:
        raise ValueError("W&B scalar readback failed")
    before = json.loads((directory / "evaluations/baseline.json").read_text())
    after = json.loads((directory / f"evaluations/updates-{updates:06d}.json").read_text())
    paired = paired_accuracy(before["scores"], after["scores"], seed=20261129)
    paired.pop("bonferroni_two_comparisons_p")
    countdown_audits = {}
    config = json.loads((directory / "approved-config.json").read_text())
    if config["benchmark"] == "countdown":
        from experiments.tcs_async_rl.countdown_independent_audit import audit
        from experiments.tcs_async_rl.toy_finalize_inference import audit_countdown

        for label, point in (("baseline", before), ("final", after)):
            replay = audit_countdown(directory, point["responses"],
                                     examples_name=f"audited-{label}-raw-examples.json")
            arithmetic = audit(directory, point["responses"],
                               output_name=f"independent-{label}-arithmetic-audit.json")
            countdown_audits[label] = {"replay": replay, "independent_arithmetic": arithmetic}
    summary = {"run": directory.name, "job_id": submission["job_id"],
               "source_commit": submission["source_commit"], "scheduler": scheduler,
               "optimizer_updates": updates, "source_inventory": source, "coverage": coverage,
               "paired": paired, "wandb": wandb,
               "baseline": {k: v for k, v in before.items() if k != "scores"},
               "final": {k: v for k, v in after.items() if k != "scores"},
               "diagnostic_first": native[0], "diagnostic_last": native[-1],
               **({"countdown_audits": countdown_audits} if countdown_audits else {})}
    write_json(directory / "toy-finalization.json", summary)
    publication = archive_snapshot(directory)
    write_json(directory / "final-publication.json", publication)
    repo = Path(__file__).resolve().parents[2]
    evidence = repo / "experiments/tcs_async_rl/evidence/toy_trials" / f"{directory.name}.json"
    evidence.parent.mkdir(exist_ok=True)
    write_json(evidence, {**summary, "hf": publication})
    relative = str(evidence.relative_to(repo))
    subprocess.run(["git", "add", relative], cwd=repo, check=True)
    subprocess.run(["git", "commit", "--only", "-m", f"Verify all source traces and final metrics for {directory.name}",
                    "--", relative], cwd=repo, check=True)
    record(repo, {"job_id": submission["job_id"], "status": "COMPLETED", "run": directory.name,
                  "optimizer_updates": updates, "hf": publication, "evidence": relative},
           summary=f"Fully finalized {directory.name}: {updates} updates and every source trace verified",
           next_action="Continue the authorized toy comparisons within the original deadline and GPU cap.")
    print(json.dumps({"run": directory.name, "coverage": coverage, "paired": paired, "hf": publication}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    finalize(parser.parse_args().directory)
