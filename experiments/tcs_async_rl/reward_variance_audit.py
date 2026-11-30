"""Audit saved training groups without changing rewards or submitting jobs."""

import argparse
import collections
import hashlib
import json
import math
import statistics
from pathlib import Path

from experiments.tcs_async_rl.toy_finalize_inference import read_trace


def summarize(groups):
    """Separate within-question variance from question-mix variance."""
    sizes = {len(group) for group in groups}
    if len(sizes) != 1 or min(sizes) < 2:
        raise ValueError("Require equal-sized groups with at least two answers")
    values = [value for group in groups for value in group]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Nonfinite training reward")
    within = statistics.mean(statistics.pvariance(group) for group in groups)
    between = statistics.pvariance([statistics.mean(group) for group in groups])
    total = statistics.pvariance(values)
    if not math.isclose(total, within + between, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("Variance decomposition failed")
    return {
        "groups": len(groups), "answers_per_group": sizes.pop(), "answers": len(values),
        "mean": statistics.mean(values), "minimum": min(values), "maximum": max(values),
        "variance_all_answers": total, "variance_between_group_means": between,
        "mean_within_group_population_variance": within,
        "mean_within_group_sample_variance": statistics.mean(statistics.variance(group) for group in groups),
        "constant_groups": sum(len(set(group)) == 1 for group in groups),
    }


def tcs_groups(root):
    result, sources = [], []
    for run, first, last in [("easy-medium-236-v1", 109, 124), ("easy-medium-236-v2", 125, 136)]:
        path = root / run / "consumed-summary-cache.json"
        cache = json.loads(path.read_text())
        sources.append({"run": run, "cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "durable_steps_included": [first, last], "kind": "previously derived trace summaries"})
        selected = set()
        for name, entry in cache.items():
            step = int(name.split("-")[-1].split(".")[0])
            if not first <= step <= last:
                continue
            selected.add(step)
            for key, question in entry["summary"]["by_question"].items():
                scores, lengths = question["scores"], question["lengths"]
                if len(scores) != 32 or len(lengths) != 32:
                    raise ValueError("TCS group has changed size")
                if sum(length == 90000 for length in lengths) != question["capped"]:
                    raise ValueError("Length-based cap reconstruction disagrees with recorded count")
                result.append({"run": run, "step": step, "question_key": key, "trace_sha256": entry["sha256"],
                               "quality": [score / 7 for score in scores], "response_lengths": lengths,
                               "cap_reconstruction": [int(length == 90000) for length in lengths]})
        if selected != set(range(first, last + 1)):
            raise ValueError("Missing durable TCS update")
    return result, sources


def countdown_groups(root, run):
    result, sources = [], []
    summaries = sorted((root / run / "training-summaries").glob("*.json"))
    if len(summaries) != 25:
        raise ValueError("Expected all 25 training updates")
    for index, path in enumerate(summaries):
        summary = json.loads(path.read_text())
        rows = read_trace(root / run, summary["path"])
        grouped = collections.defaultdict(list)
        for row in rows:
            grouped[row["group_index"]].append(row)
        if len(grouped) != 8 or any(len(group) != 8 for group in grouped.values()):
            raise ValueError("Countdown training groups differ from approved 8 by 8 setup")
        for group_index, group in grouped.items():
            if len({row["metadata"]["source_row"] for row in group}) != 1:
                raise ValueError("Countdown group contains different questions")
            result.append({"run": run, "step": summary["optimizer_step"], "group_index": group_index,
                           "quality": [row["reward"]["solved"] for row in group],
                           "shaped_reward": [row["reward"]["reward"] for row in group]})
        sources.append({"run": run, "trace": summary["path"], "sha256": summary["sha256"],
                        "readback": "size and SHA-256 verified against immutable archive index"})
        if (index + 1) % 5 == 0:
            print(f"Verified {run}: {index + 1}/25 updates", flush=True)
    return result, sources


def penalty_counterfactual(groups, cost):
    quality = [group["quality"] for group in groups]
    shaped = [[value - cost * cap for value, cap in zip(group["quality"], group["cap_reconstruction"])]
              for group in groups]
    activated = [values for original, values in zip(quality, shaped)
                 if len(set(original)) == 1 and len(set(values)) > 1]
    maximum_advantage = max((abs(value - statistics.mean(group)) / (statistics.stdev(group) + 1e-6)
                             for group in activated for value in group), default=0)
    return {"not_a_training_result": True, "normalized_cap_cost": cost, "summary": summarize(shaped),
            "constant_quality_groups_activated": len(activated),
            "maximum_standardized_advantage_in_activated_groups": maximum_advantage,
            "cap_reconstruction": "length equals 90000; per-question counts match recorded cap counts"}


def audit(root, output):
    output.mkdir(parents=True, exist_ok=False)
    tcs, sources = tcs_groups(root)
    groups = {"tcs": tcs}
    results = {"tcs": {"quality": summarize([group["quality"] for group in tcs]),
                       "offline_cap_cost_005": penalty_counterfactual(tcs, 0.05)}}
    for method in ("grpo", "cispo"):
        run = f"toy-cd-4b-solvable-{method}-s1701-v3"
        rows, readbacks = countdown_groups(root, run)
        groups[run] = rows
        sources.extend(readbacks)
        results[run] = {field: summarize([row[field] for row in rows]) for field in ("quality", "shaped_reward")}
    evidence = {"scope": "Existing training groups only; no new training, no reward or hyperparameter changes",
                "normalization": "TCS rubric score divided by 7; Countdown solve indicator is 0/1. Shaped returns can be negative.",
                "uncertainty": "Descriptive empirical variances, not confidence intervals or a matched task comparison",
                "sources": sources, "results": results}
    for name, value in [("audit.json", evidence), ("input-groups.json", groups)]:
        (output / name).write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.output)
