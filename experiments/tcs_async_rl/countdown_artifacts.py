"""Replay exact Countdown decisions and retain portable multi-turn evidence."""

import collections
import json
import statistics
from pathlib import Path

from experiments.tcs_async_rl.countdown_env import REWARD_SETTINGS, CountdownEpisode
from experiments.tcs_async_rl.countdown_math import evaluate
from experiments.tcs_async_rl.gsm8k_artifacts import duplicate_fraction, write_json, write_rows
from experiments.tcs_async_rl.rl_artifacts import file_sha256, portable_sample


def numeric_rows(samples):
    rows = []
    for sample in samples:
        row = portable_sample(sample.to_dict() if hasattr(sample, "to_dict") else sample)
        row.pop("judge_identity")
        if row["status"] not in ("completed", "truncated"):
            raise ValueError("An inference failure is not a Countdown reward")
        meta = row["metadata"]
        if meta["reward_protocol"] != REWARD_SETTINGS["protocol"]:
            raise ValueError("Archived Countdown transcript has another reward protocol")
        episode = CountdownEpisode(meta["countdown_task"], allow_give_up=meta["allow_give_up"])
        for turn in meta["countdown_transcript"]:
            if episode.step(turn["name"], turn["arguments"]) != turn["feedback"]:
                raise ValueError("Recorded feedback differs from exact environment replay")
        if episode.finish(capped=row["status"] == "truncated") != row["reward"] or episode.outcome != meta["countdown_outcome"]:
            raise ValueError("Recorded reward differs from exact transcript replay")
        if len(row["loss_mask"]) != row["response_length"] or len(row["rollout_log_probs"]) != row["response_length"]:
            raise ValueError("Countdown token, log-probability and loss-mask lengths differ")
        rows.append(row)
    return rows


def summarize_rows(rows):
    if not rows:
        raise ValueError("Empty Countdown sample")
    results = [row["reward"] for row in rows]
    solvable = [r for r in results if r["solvable"]]
    impossible = [r for r in results if not r["solvable"]]
    solve_rate = statistics.mean(r["solved"] for r in solvable) if solvable else 0.0
    metrics = {
        "solvable_questions": len(solvable), "impossible_questions": len(impossible),
        "solvable_solve_rate": solve_rate,
        "impossible_give_up_rate": statistics.mean(r["gave_up"] for r in impossible) if impossible else 0.0,
        "false_give_up_rate": statistics.mean(r["gave_up"] for r in solvable) if solvable else 0.0,
        "mixed_terminal_accuracy": statistics.mean(r["solved"] or (not r["solvable"] and r["gave_up"])
                                                   for r in results),
        "mean_shaped_return": statistics.mean(r["reward"] for r in results),
        "mean_tool_calls": statistics.mean(r["calls"] for r in results),
        "mean_invalid_calls": statistics.mean(r["invalid"] for r in results),
        "budget_exhausted_fraction": statistics.mean(r["budget_exhausted"] for r in results),
        "mean_assistant_tokens": statistics.mean(sum(row["loss_mask"]) for row in rows),
    }
    searches = []
    for row in rows:
        checks, valid = [], []
        for turn in row["metadata"]["countdown_transcript"]:
            expression = turn["arguments"].get("expression")
            if turn["name"] != "check" or not isinstance(expression, str) or len(expression) > 512:
                continue
            _, error, normalized = evaluate(expression, row["metadata"]["countdown_task"]["numbers"])
            checks.append(normalized)
            if error is None:
                valid.append(normalized)
        searches.append({"unique_checks": len(set(checks)), "unique_valid_expressions": len(set(valid)),
                         "exact_repeated_check_fraction": (len(checks)-len(set(checks)))/len(checks) if checks else 0.0})
    metrics.update({"mean_"+key: statistics.mean(search[key] for search in searches) for key in searches[0]})
    for band in ("b0_easy", "b1_4-7", "b2_2-3", "b3_1"):
        band_rows = [row for row in rows if row["metadata"]["countdown_task"]["band"] == band]
        if band_rows:
            metrics[f"solve_rate_{band}"] = statistics.mean(row["reward"]["solved"] for row in band_rows)
    return {"answers": len(rows), "correct": sum(r["solved"] for r in results), "accuracy": solve_rate,
            "capped_fraction": statistics.mean(row["status"] == "truncated" for row in rows),
            "mean_response_tokens": statistics.mean(row["response_length"] for row in rows), "metrics": metrics}


def log_training(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    root = Path(args.save_debug_rollout_data).parent.parent
    rows = numeric_rows(samples)
    output = root / "rollout_data" / f"rollout-{rollout_id}.jsonl.gz"
    write_rows(output, rows)
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["group_index"]].append(row["reward"])
    report = {"optimizer_step": rollout_id, **summarize_rows(rows), "groups": len(groups),
              "duplicate_fraction": duplicate_fraction(rows),
              "varied_groups": sum(len({r["reward"] for r in rs}) > 1 for rs in groups.values()),
              "terminal_varied_groups": sum(len({r["terminal_reward"] for r in rs}) > 1 for rs in groups.values()),
              "path": str(output.relative_to(root)), "sha256": file_sha256(output)}
    folder = root / "training-summaries"
    folder.mkdir(exist_ok=True)
    write_json(folder / f"{rollout_id:06d}.json", report)
    return False


def export_evaluation(args, *, rollout_id, optimizer_updates):
    import torch  # Only the allocation reads its trusted native snapshot.

    root = Path(args.save_debug_rollout_data).parent.parent
    source = Path(args.save_debug_rollout_data.format(rollout_id=f"eval_{rollout_id}"))
    rows = numeric_rows(torch.load(source, map_location="cpu", weights_only=False)["samples"])
    expected = {json.loads(line)["metadata"]["source_row"] for line in (root / "validation.jsonl").read_text().splitlines()}
    actual = [row["metadata"]["source_row"] for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Countdown evaluation rows are missing, repeated, or changed")
    folder = root / "evaluations"
    folder.mkdir(exist_ok=True)
    name = "baseline" if optimizer_updates == 0 else f"updates-{optimizer_updates:06d}"
    output = folder / f"{name}.jsonl.gz"
    write_rows(output, rows)
    scores = {str(row["metadata"]["source_row"]): row["reward"]["solved"]
              for row in rows if row["reward"]["solvable"]}
    result = {"optimizer_updates": optimizer_updates, "rollout_id": rollout_id, **summarize_rows(rows),
              "responses": str(output.relative_to(root)), "sha256": file_sha256(output), "scores": scores,
              "outcomes": {str(row["metadata"]["source_row"]): row["reward"] for row in rows}}
    write_json(folder / f"{name}.json", result)
    source.unlink()
    return result
