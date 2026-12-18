"""Profile the completed medium/hard run and preview a paper-disjoint strategy pilot.

Run locally with python -m experiments.tcs_async_rl.strategy_efficiency RUNS.
Only reads training artifacts. No inference, judge calls, training files or jobs.
"""

import argparse
import collections
import datetime
import json
import math
import random
import re
import statistics
from dataclasses import dataclass, replace
from pathlib import Path

from experiments.tcs_async_rl.medium_hard_filter import group_decision
from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.rl_inputs import question_set_key, read_bundle

HERE = Path(__file__).resolve().parent
SOURCE = "medium-hard-group8-v1"
GENERATION_SHA = "8a30c2854f60ebeb2dfa2847be5e286bc496a1daaa5d26a3618c150f015a29f8"
PANEL_SEED = 20261213
VALIDATION_SIZE = 64


@dataclass(frozen=True)
class Visit:
    index: int
    key: str
    scores: tuple
    tokens: int
    consumed: bool

    @property
    def retained(self):
        return group_decision(self.scores)[0]


def varied(scores):
    return min(scores) != max(scores)


def promising(scores):
    return varied(scores) and max(scores) >= 2


def load_questions(runs, name):
    config = json.loads((HERE / f"rl_{name.replace('-', '_')}.json").read_text())
    training = json.loads((HERE / config["training_config"]).read_text())
    rows, _ = read_bundle(
        runs / name / "input.json",
        expected_sha256=config["dataset_sha256"],
        training=training,
        contract=config["dataset_contract"],
    )
    return {question_key(row): row for row in rows}


def visits(rows, consumed, questions, *, allow_repeats=False):
    """Audit whole draws. Historical selection needs unique questions, live training can revisit them."""
    groups = collections.defaultdict(list)
    seen = set()
    for row in rows:
        if row["sample_index"] in seen or row["question_key"] not in questions:
            raise ValueError("Duplicate sample or unknown question")
        seen.add(row["sample_index"])
        groups[row["group_index"]].append(row)
    if not allow_repeats and len(groups) != len({row["question_key"] for row in rows}):
        raise ValueError("This audit requires one visit per question")
    output = []
    for index, samples in sorted(groups.items()):
        samples.sort(key=lambda row: row["sample_index"])
        if len({row["question_key"] for row in samples}) != 1:
            raise ValueError("Mixed questions")
        if len(samples) < 8:
            continue  # Still excluded from the fresh pool by the caller.
        scores = tuple(s["score"] for s in samples)
        key = samples[0]["question_key"]
        keep, _ = group_decision(scores)
        if index in consumed and (not keep or sorted(scores) != sorted(consumed[index][key]["scores"])):
            raise ValueError("Consumed group differs from the generated scores or filter")
        output.append(Visit(index, key, scores, sum(s["response_length"] for s in samples), index in consumed))
    if sum(v.consumed for v in output) != len(consumed):
        raise ValueError("Missing or incomplete consumed group")
    return output


def summarize(records):
    used = [v for v in records if v.consumed]
    return {
        "groups": len(records),
        "tokens": sum(v.tokens for v in records),
        "rejected_tokens": sum(v.tokens for v in records if not v.retained),
        "retained": sum(v.retained for v in records),
        "retained_varied": sum(v.retained and varied(v.scores) for v in records),
        "consumed": len(used),
        "consumed_max_score_counts": dict(sorted(collections.Counter(int(max(v.scores)) for v in used).items())),
        "consumed_answers_5_plus": sum(score >= 5 for v in used for score in v.scores),
        "consumed_varied": sum(varied(v.scores) for v in used),
        "consumed_varied_2_plus": sum(promising(v.scores) for v in used),
        "consumed_varied_3_plus": sum(varied(v.scores) and max(v.scores) >= 3 for v in used),
    }


def pilot_progress(rows, questions, cache, published_steps, *, gpu_hours):
    """Reconcile live eight-answer draws with batches that have published weights.

    One optimizer batch can straddle an epoch boundary and include the same
    question twice. The monitor stores the scores by question across that
    whole batch. Match those totals while measuring variation per draw.
    """
    if not math.isfinite(gpu_hours) or gpu_hours <= 0:
        raise ValueError("Require positive elapsed GPU-hours")
    batches = {}
    for entry in cache.values():
        batch = entry["summary"]
        (step,) = batch["rollout_ids"]
        if step in published_steps:
            if step in batches:
                raise ValueError("Duplicate published batch")
            batches[step] = batch
    if set(batches) != set(published_steps):
        raise ValueError("Missing published batch")
    complete = visits(rows, {}, questions, allow_repeats=True)
    by_index = {v.index: v for v in complete}
    used = set()
    for batch in batches.values():
        scores = collections.defaultdict(list)
        for group in batch["prompt_groups"]:
            index = group["group_index"]
            if index in used or index not in by_index:
                raise ValueError("Repeated or incomplete consumed draw")
            v = by_index[index]
            if not v.retained or group["samples"] != len(v.scores) or group["varied_rewards"] != varied(v.scores):
                raise ValueError("Consumed draw differs from the original filter or group")
            scores[v.key].extend(v.scores)
            used.add(index)
        expected = {k: sorted(d["scores"]) for k, d in batch["by_question"].items()}
        if not scores or {k: sorted(s) for k, s in scores.items()} != expected:
            raise ValueError("Consumed batch differs from the generated grades")
    records = [replace(v, consumed=v.index in used) for v in complete]
    hard = [
        v for v in records if questions[v.key]["difficulty"] == "hard" and questions[v.key]["prompt_type"] == "proof_strategy"
    ]
    useful = [v for v in hard if v.consumed and varied(v.scores)]
    return {
        "graded_answers": len(rows),
        "incomplete_groups": len({r["group_index"] for r in rows}) - len(records),
        "filter_rejections": dict(collections.Counter(group_decision(v.scores)[1] for v in records if not v.retained)),
        "complete": summarize(records),
        "hard_strategy": summarize(hard),
        "published_updates": len(batches),
        "gpu_hours": gpu_hours,
        "updates_per_gpu_hour": len(batches) / gpu_hours,
        "consumed_varied_hard_per_gpu_hour": len(useful) / gpu_hours,
        "distinct_consumed_varied_hard": len({v.key for v in useful}),
        "distinct_consumed_varied_hard_2_plus": len({v.key for v in useful if promising(v.scores)}),
    }


def split_check(hard, papers, *, repeats=10000):
    """Use sample ID order, never completion order. Resample whole papers across both strata."""
    table = collections.defaultdict(lambda: [0] * 6)
    for v in hard:
        offset = 0 if promising(v.scores[:4]) else 3
        counts = table[papers[v.key]]
        counts[offset] += 1
        counts[offset + 1] += int(varied(v.scores[4:]))
        counts[offset + 2] += int(promising(v.scores[4:]))

    def totals(values):
        return [sum(column) for column in zip(*values, strict=True)]

    values = list(table.values())
    if not values:
        raise ValueError("No complete strategy groups")
    a, b, c, d, e, f = totals(values)
    rng = random.Random(PANEL_SEED)
    gaps = []
    for _ in range(repeats):
        n, x, _, m, y, _ = totals(rng.choices(values, k=len(values)))
        if n and m:
            gaps.append(x / n - y / m)
    if not gaps:
        raise ValueError("Both first-four strata required")
    gaps.sort()
    return {
        "first_four_varied_and_max_ge_2": {"groups": a, "last_four_varied": b, "last_four_promising": c},
        "other": {"groups": d, "last_four_varied": e, "last_four_promising": f},
        "varied_difference": b / a - e / d,
        "paper_bootstrap_95": [gaps[int(len(gaps) * q)] for q in (0.025, 0.975)],
        "papers": len(values),
        "valid_draws": len(gaps),
        "seed": PANEL_SEED,
        "limits": "Exploratory same-visit association. No training effect, future-policy or independent-seed estimate.",
    }


def preview(questions, prior_papers, observed, records, *, panel_size=VALIDATION_SIZE):
    """Preview only. History chooses questions, never answers or policy gradients."""
    history = {v.key for v in records if v.retained and promising(v.scores)}
    candidates = {k: q for k, q in questions.items() if q["prompt_type"] == "proof_strategy"}
    known = sorted(history.intersection(candidates))
    excluded = prior_papers | {questions[k]["paper_id"] for k in observed}
    unseen = {k: q for k, q in candidates.items() if k not in observed and q["difficulty"] == "hard"}
    by_paper = collections.defaultdict(list)
    for key, q in sorted(unseen.items()):
        if q["paper_id"] not in excluded:
            by_paper[q["paper_id"]].append(key)
    rng = random.Random(PANEL_SEED)
    panel_papers = set(rng.sample(sorted(by_paper), panel_size))
    panel = [rng.choice(by_paper[p]) for p in sorted(panel_papers)]
    fresh = rng.sample(sorted(k for k, q in unseen.items() if q["paper_id"] not in panel_papers), len(known))
    train = known + fresh
    if panel_papers.intersection(questions[k]["paper_id"] for k in train):
        raise ValueError("Training and development papers overlap")
    if {questions[k]["problem"] for k in panel}.intersection(questions[k]["problem"] for k in train):
        raise ValueError("Training and development problems overlap")
    return {"history": known, "fresh": fresh, "validation": panel}, len(by_paper)


def systems(run, args):
    metrics = json.loads((run / "terminal-audit/native-metrics.json").read_text())
    gpu = [json.loads(line)["devices"] for line in (run / "gpu-allocation-snapshots.jsonl").read_text().splitlines()]
    capacity = collections.defaultdict(set)
    for line in (run / "events/inference_controller.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["type"] == "engine_env_report":
            capacity[row["cell_id"]].add(row["server_info"]["max_total_num_tokens"])
    if len(capacity) != args["rollout_num_gpus"] // args["rollout_num_gpus_per_engine"] or any(
        len(values) != 1 for values in capacity.values()
    ):
        raise ValueError("Inconsistent engine capacity reports")
    engines = [min(values) for values in capacity.values()]
    pattern = re.compile(r"Decode batch, #running-req: (\d+).*?full token usage: ([\d.]+).*?#queue-req: (\d+)")
    decode = [
        match.groups() for line in (run / "rl-smoke.log").read_text().splitlines() if (match := pattern.search(line))
    ]
    calls = {}
    durations = []
    for line in (run / "judging/budget.jsonl").read_text().splitlines():
        entry = json.loads(line)
        at = datetime.datetime.fromisoformat(entry["at"])
        if entry["event"] == "reserved":
            calls[entry["call_id"]] = at
        elif entry["event"] == "settled":
            durations.append((at - calls.pop(entry["call_id"])).total_seconds())
    if calls:
        raise ValueError("Unresolved judge reservations")
    return {
        "updates": len(metrics),
        "trainer_wait_seconds": sum(m["perf/train_wait_time"] for m in metrics),
        "trainer_active_seconds": sum(m["perf/train_time"] for m in metrics),
        "weight_update_seconds": sum(m["perf/update_weights_time"] for m in metrics),
        "gpu_snapshots": len(gpu),
        "mean_busy_pct_by_device": [
            statistics.mean(d["gpu_busy_percent"] for d in dev) for dev in zip(*gpu, strict=True)
        ],
        "logged_decode_lines": len(decode),
        "mean_running_per_logged_engine": statistics.mean(int(d[0]) for d in decode),
        "peak_logged_token_fraction": max(float(d[1]) for d in decode),
        "peak_logged_queue": max(int(d[2]) for d in decode),
        "engine_token_capacity": engines,
        "engine_request_limit": args["sglang_max_running_requests"],
        "full_context_requests_per_engine": min(engines) // args["sglang_context_length"],
        "max_concurrent_samples": args["async_max_concurrent_samples"],
        "judge_calls_including_controls": len(durations),
        "judge_median_reservation_seconds": statistics.median(durations),
        "judge_total_reservation_seconds": sum(durations),
        "limits": "Deduplicated logs and sampled utilization. Generation overlaps training. Reservations include overhead.",
    }


def estimate_cadence(args, runtime, tokens, hard):
    """Steady-state scenarios at historical token throughput, with no credit for extra concurrency."""
    seconds = runtime["trainer_wait_seconds"] + runtime["trainer_active_seconds"]
    tps = tokens / seconds
    group_size = args["n_samples_per_prompt"]
    tokens_per_answer = sum(v.tokens for v in hard) / (len(hard) * group_size)
    retention = sum(v.retained for v in hard) / len(hard)
    # Deliberately leave two full contexts per engine below the historical cache ceiling.
    per_engine = min(runtime["engine_request_limit"], runtime["full_context_requests_per_engine"] - 2)
    parallel = per_engine * len(runtime["engine_token_capacity"])
    parallel -= parallel % group_size
    proposed_batch = args["global_batch_size"] // 2
    if proposed_batch < group_size or proposed_batch % group_size or parallel < group_size:
        raise ValueError("Batch and concurrency must admit whole groups")
    train_seconds = runtime["trainer_active_seconds"] / runtime["updates"] * proposed_batch / args["global_batch_size"]
    scenarios = []
    for accepted in (retention, 0.60, 0.75):
        seconds_to_generate = proposed_batch * tokens_per_answer / (accepted * tps)
        scenarios.append(
            {
                "assumed_group_retention": accepted,
                "steady_minutes_at_full_overlap": max(train_seconds, seconds_to_generate) / 60,
                "steady_minutes_at_half_overlap": (
                    max(train_seconds, seconds_to_generate) + 0.5 * min(train_seconds, seconds_to_generate)
                )
                / 60,
            }
        )
    return {
        "historical_response_tokens_per_second": tps,
        "historical_hard_strategy_mean_response_tokens": tokens_per_answer,
        "historical_minutes_per_update": seconds / runtime["updates"] / 60,
        "proposed_override_preview": {
            "global_batch_size": proposed_batch,
            "rollout_batch_size": proposed_batch // group_size,
            "async_max_concurrent_samples": parallel,
            "sglang_max_running_requests": per_engine,
        },
        "assumed_minutes_training_per_update": train_seconds / 60,
        "scenarios": scenarios,
        "limits": "Planning arithmetic. No startup, final drain, tail effects, or measured speed or quality gain.",
    }


def analyze(runs):
    run = runs / SOURCE
    questions = load_questions(runs, SOURCE)
    prior = load_questions(runs, "easy-medium-group8-v3")
    trace = run / "review-05/all-completed.json"
    if file_sha256(trace) != GENERATION_SHA:
        raise ValueError("Expected the final inventory with all shutdown grades")
    rows = json.loads(trace.read_text())["rows"]
    cache = json.loads((run / "consumed-summary-cache.json").read_text())
    consumed = {}
    for batch in cache.values():
        summary = batch["summary"]
        for g in summary["prompt_groups"]:
            if g["group_index"] in consumed:
                raise ValueError("Repeated consumed group")
            consumed[g["group_index"]] = summary["by_question"]
    records = visits(rows, consumed, questions)
    by_type = collections.defaultdict(list)
    for v in records:
        q = questions[v.key]
        by_type[q["difficulty"] + "_" + q["prompt_type"]].append(v)
    hard = by_type["hard_proof_strategy"]
    papers = {k: q["paper_id"] for k, q in questions.items()}
    splits, available = preview(
        questions, {q["paper_id"] for q in prior.values()}, {r["question_key"] for r in rows}, records
    )
    args = json.loads((run / "resolved-config.json").read_text())["args"]
    runtime = systems(run, args)
    if len(records) != 732 or len(consumed) != 256 or runtime["updates"] != 8:
        raise ValueError("Incomplete historical run")
    lengths = [
        r["response_length"]
        for r in rows
        if questions[r["question_key"]]["prompt_type"] == "proof_strategy"
        and questions[r["question_key"]]["difficulty"] == "hard"
    ]
    tokens = sum(r["response_length"] for r in rows)
    return {
        "source": SOURCE,
        "source_sha256": {
            str(p.relative_to(run)): file_sha256(p) for p in (trace, run / "consumed-summary-cache.json")
        },
        "system": runtime,
        "generated": len(rows),
        "response_tokens": tokens,
        "all_complete": summarize(records),
        "strata": {name: summarize(vs) for name, vs in sorted(by_type.items())},
        "hard_strategy_split_check": split_check(hard, papers),
        "hard_strategy_length_counts": {
            n: sum(length <= n for length in lengths) for n in (16384, 32768, 49152, 65536, 90000)
        },
        "preview_only": {
            "seed": PANEL_SEED,
            "eligible_validation_papers": available,
            "cadence": estimate_cadence(args, runtime, tokens, hard),
            "splits": {
                name: {
                    "questions": len(keys),
                    "papers": len({papers[k] for k in keys}),
                    "difficulties": dict(collections.Counter(questions[k]["difficulty"] for k in keys)),
                    "question_set_key": question_set_key([questions[k] for k in keys]),
                }
                for name, keys in splits.items()
            },
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    print(json.dumps(analyze(parser.parse_args().runs), indent=2))
