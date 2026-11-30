"""Verify zero-update toy probes, including actual checkpoint reload comparisons."""

import argparse
import datetime
import gzip
import hashlib
import json
import random
import shlex
import subprocess
import tempfile
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.native_metrics import read_native_metrics
from experiments.tcs_async_rl.rl_archive import archive_snapshot, read_index
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.rl_job_state import record
from experiments.tcs_async_rl.rl_smoke import initial_optimizer_updates
from experiments.tcs_async_rl.watch_group import remote_state


def verify_zero_updates(directory):
    complete = json.loads((directory / "control-complete.json").read_text())
    if (not complete.get("completed") or not complete.get("evaluation_only")
            or complete["optimizer_updates"] != 0 or complete["uninformative"]):
        raise ValueError("Require an explicitly completed zero-update evaluation")
    config_path = directory / "approved-config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    initial = initial_optimizer_updates(config)
    submission = json.loads((directory / "submission.json").read_text()) if initial else None
    submitted = datetime.datetime.fromisoformat(submission["submitted_at_utc"]) if submission else None
    for path in (directory / "events").glob("*.jsonl"):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("type") == "metric" and "train/pg_loss" in row.get("metrics", {}):
                    stamp = datetime.datetime.fromisoformat(row["timestamp"]) if row.get("timestamp") else None
                    inherited = (initial and isinstance(row.get("rollout_id"), int)
                                 and row["rollout_id"] < initial and stamp is not None and stamp < submitted)
                    if not inherited:
                        raise ValueError("Inference-only job contains a new native optimizer metric")
    if read_native_metrics(directory, allow_pending=True, require_publication=True):
        raise ValueError("Inference-only job contains published optimizer updates")


def source_trace_inventory(remote_run):
    code = """import json
from pathlib import Path
root=Path(REMOTE_RUN)
print(json.dumps({str(p.relative_to(root)):p.stat().st_size
    for folder in ('rollout_data','evaluations') for p in (root/folder).rglob('*.gz')
    if p.is_file() and not p.is_symlink()}))
""".replace("REMOTE_RUN", repr(remote_run))
    return json.loads(subprocess.check_output(
        ["ssh", "amd", "python3 -c " + shlex.quote(code)], text=True, timeout=60))


def read_trace(directory, name):
    entry = read_index(directory)[name]
    submission = json.loads((directory / "submission.json").read_text())
    # Concurrent audits must not share or unlink one another's readback.
    with tempfile.TemporaryDirectory(prefix="miles-trace-read-") as temporary:
        target = Path(temporary) / "trace.jsonl.gz"
        subprocess.run(["rsync", "-a", f"amd:{submission['remote_run']}/{name}", str(target)],
                       check=True, timeout=60)
        if target.stat().st_size != entry["bytes"] or file_sha256(target) != entry["sha256"]:
            raise ValueError("Source trace differs from its immutable verified archive")
        with gzip.open(target, "rt") as stream:
            return [json.loads(line) for line in stream]


def checksum_events(directory):
    with (directory / "events/main.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    submission = json.loads((directory / "submission.json").read_text())
    submitted = datetime.datetime.fromisoformat(submission["submitted_at_utc"])
    return [row for row in rows if row["type"] == "inference_engine_weight_checksum"
            and datetime.datetime.fromisoformat(row["timestamp"]) >= submitted]


def audit_countdown(directory, trace="evaluations/baseline.jsonl.gz", *, examples_name="audited-raw-examples.json"):
    from experiments.tcs_async_rl.countdown_artifacts import summarize_rows
    from experiments.tcs_async_rl.countdown_env import CountdownEpisode

    rows = read_trace(directory, trace)
    for row in rows:
        meta = row["metadata"]
        episode = CountdownEpisode(meta["countdown_task"], allow_give_up=meta["allow_give_up"],
                                   reward_protocol=meta["reward_protocol"])
        for turn in meta["countdown_transcript"]:
            if episode.step(turn["name"], turn["arguments"]) != turn["feedback"]:
                raise ValueError("Portable inference feedback fails independent exact replay")
        if episode.finish(capped=row["status"] == "truncated") != row["reward"]:
            raise ValueError("Portable inference reward fails independent exact replay")
    selected = random.Random(20261129).sample(range(len(rows)), min(3, len(rows)))
    examples = sorted(set(selected) | {i for i, row in enumerate(rows) if row["reward"]["solved"]})
    write_json(directory / examples_name, {
        "random_seed": 20261129, "random_indices": selected, "all_successes_also_included": True,
        "examples": [{"index": i, "task": rows[i]["metadata"]["countdown_task"],
                      "transcript": rows[i]["metadata"]["countdown_transcript"],
                      "assistant_and_tool_messages": rows[i]["metadata"]["messages"],
                      "reward": rows[i]["reward"], "status": rows[i]["status"]} for i in examples]})
    return {"exact_replayed_trajectories": len(rows), "recomputed": summarize_rows(rows),
            "raw_examples": examples_name}


def compare_reload(directory, source):
    original = directory.parent / source["run"]
    old = next(row for row in checksum_events(original) if row["rollout_id"] == source["checkpoint_iteration"])
    new = checksum_events(directory)[0]
    equal_weights = old["engine_checksums"] == new["engine_checksums"]
    comparison = source.get("comparison", "exact_replay")
    if comparison == "weights_only":
        if not source.get("reason"):
            raise ValueError("A weights-only check needs its predeclared changed-evaluation reason")
        return {"source": source, "published_weight_checksums_equal": equal_weights,
                "exact_replay_attempted": False, "reason": source["reason"]}
    if comparison != "exact_replay":
        raise ValueError("Unknown checkpoint comparison mode")
    old_summary = json.loads((original / f"evaluations/updates-{source['checkpoint_iteration']+1:06d}.json").read_text())
    old_rows = read_trace(original, old_summary["responses"])
    new_rows = read_trace(directory, "evaluations/baseline.jsonl.gz")
    by_key = lambda rows: {str(row["metadata"]["source_row"]): row for row in rows}
    a, b = by_key(old_rows), by_key(new_rows)
    if len(a) != len(old_rows) or len(b) != len(new_rows) or a.keys() != b.keys():
        raise ValueError("Reload comparison has changed or duplicate question IDs")
    changed = [key for key in a if (a[key]["tokens"] != b[key]["tokens"]
               or a[key]["reward"] != b[key]["reward"] or a[key]["response"] != b[key]["response"])]
    changed_rewards = [key for key in a if a[key]["reward"] != b[key]["reward"]]
    return {"source": source, "questions": len(a), "exact_matching_questions": len(a)-len(changed),
            "all_tokens_and_rewards_equal": not changed, "changed_response_ids": changed,
            "changed_reward_ids": changed_rewards, "all_rewards_equal": not changed_rewards,
            "strict_diagnostic_passed": equal_weights and not changed,
            "published_weight_checksums_equal": equal_weights,
            "published_weight_digest": hashlib.sha256(json.dumps(old["engine_checksums"], sort_keys=True).encode()).hexdigest()}


def finalize(directory):
    config = json.loads((directory / "approved-config.json").read_text())
    if not config.get("evaluation_only"):
        raise ValueError("Configuration does not declare an inference-only probe")
    verify_zero_updates(directory)
    submission = json.loads((directory / "submission.json").read_text())
    scheduler = remote_state(submission["job_id"])
    monitor = json.loads((directory / "monitor-complete.json").read_text())
    if scheduler["state"] != "COMPLETED" or scheduler["exit_code"] != "0:0" or monitor["remaining_trace_files"]:
        raise ValueError("Require successful terminal scheduler state and a fully drained observer")
    traces, archived = source_trace_inventory(submission["remote_run"]), read_index(directory)
    if not traces or any(name not in archived or archived[name]["bytes"] != size for name, size in traces.items()):
        raise ValueError("Source inference traces lack complete immutable coverage")
    summary = json.loads((directory / "evaluations/baseline.json").read_text())
    result = {"run": directory.name, "job_id": submission["job_id"], "scheduler": scheduler,
              "optimizer_updates": 0, "evaluation_only": True,
              "coverage": {"all_source_traces_covered": True, "remote_trace_files": len(traces),
                           "remote_trace_bytes": sum(traces.values())},
              "evaluation": {key: value for key, value in summary.items() if key not in ("scores", "outcomes")},
              "wandb": {"training_rows_expected": 0, "reason": "No optimizer update occurred"}}
    if config.get("evaluation_source"):
        result["reload"] = compare_reload(directory, config["evaluation_source"])
        from experiments.tcs_async_rl.countdown_sampled_protocol import PROFILE

        if (config.get('stochastic_validation', {}).get('profile') == PROFILE
                and not result['reload']['published_weight_checksums_equal']):
            raise ValueError('Sampled comparison did not restore the declared fixed policy parameters')
        repair = directory / "inherited-history-annotation.json"
        if repair.exists():
            result["wandb"]["inherited_history_annotation"] = json.loads(repair.read_text())
    if config["benchmark"] == "countdown":
        from experiments.tcs_async_rl.countdown_independent_audit import audit

        result["replay"] = audit_countdown(directory)
        result["independent_arithmetic"] = audit(directory, summary['responses'])
    write_json(directory / "toy-inference-finalization.json", result)
    publication = archive_snapshot(directory)
    write_json(directory / "final-publication.json", publication)
    repo = Path(__file__).resolve().parents[2]
    evidence = Path("experiments/tcs_async_rl/evidence/toy_trials") / f"{directory.name}.json"
    write_json(repo / evidence, {**result, "hf": publication})
    subprocess.run(["git", "add", str(evidence)], cwd=repo, check=True)
    subprocess.run(["git", "commit", "--only", "-m", f"Verify zero-update inference for {directory.name}",
                    "--", str(evidence)], cwd=repo, check=True)
    outcome = "Every source inference trace archived"
    if "reload" in result:
        reloaded = result['reload']
        outcome = f"Reload weights match={reloaded['published_weight_checksums_equal']}"
        if 'exact_matching_questions' in reloaded:
            outcome += f"; exact responses={reloaded['exact_matching_questions']}/{reloaded['questions']}"
        else:
            outcome += "; changed evaluation protocol, no exact-response claim"
    record(repo, {"job_id": submission["job_id"], "status": "COMPLETED", "run": directory.name,
                  "optimizer_updates": 0, "hf": publication, "evidence": str(evidence)},
           summary=f"Archived {directory.name}: zero new updates. {outcome}",
           next_action="Continue the authorized toy exploration and inspect actual solves.")
    print(json.dumps({"run": directory.name, "evaluation": result["evaluation"], "reload": result.get("reload"),
                      "hf": publication}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    finalize(parser.parse_args().directory)
