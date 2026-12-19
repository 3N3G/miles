"""Reconcile the frozen strategy screens. Run after recording both masked readings."""

import argparse
import collections
import gzip
import hashlib
import json
import random
import statistics
from pathlib import Path

from experiments.tcs_async_rl.diagnose_rl import judge_receipts
from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.rubric_judge import rubric_items
from experiments.tcs_async_rl.strategy_blind_pairs import select_indices
from experiments.tcs_async_rl.strategy_checkpoint import read
from experiments.tcs_async_rl.strategy_pilot import HERE, write_once
from experiments.tcs_async_rl.toy_countdown_stochastic_analysis import paired_change

EVIDENCE = HERE / "evidence"
BEFORE = "strategy-before-bedrock-v1"
AFTER = "strategy-after-bedrock-v1"


def audit_rows(run, panel, out, indices):
    summary = read(run / "screen-summary.json")
    complete = read(run / "screen-complete.json")
    path = run / "rollout_data" / Path(complete["responses"]).name
    questions = read(run / "input.json")["questions"]
    keys = panel["keys"]["validation"] + panel["keys"]["fit"]
    if (
        complete["optimizer_updates"] != 0
        or complete["checkpoint_rollout_id"] != {BEFORE: -1, AFTER: 14}[run.name]
        or not complete["publication"]["matches_source"]
        or file_sha256(path) != complete["responses_sha256"]
        or file_sha256(run / "input.json") != panel["bundles"]["screen"]["sha256"]
        or [question_key(q) for q in questions] != keys
        or [q["question_key"] for q in summary["questions"]] != keys
        or not read(run / "runtime-acceptance.json")["runtime_acceptance_passed"]
    ):
        raise ValueError("Mismatched screen, response archive or input order")
    rows = {}
    with gzip.open(path) as stream:
        for line in stream:
            s = json.loads(line)
            i = s["index"]
            if i in rows or not 0 <= i < 640:
                raise ValueError("Unexpected answer position")
            key = keys[i // 8]
            q = questions[i // 8]
            if (
                s["metadata"]["question_key"] != key
                or s["prompt"] != q["formatted_prompt"]
                or s["label"] != q["answer"]
                or len(s["tokens"]) != q["prompt_tokens"] + s["response_length"]
                or s["status"] not in ("completed", "truncated")
            ):
                raise ValueError("Mismatched prompt, reference or status")
            decisions = judge_receipts(run, q, s)["candidate_decisions"][0]
            points = dict(rubric_items(q["rubric"]))
            earned = {d["item"]: points[d["item"]] for d in decisions if d["satisfied"]}
            score = sum(earned.values())
            if score != s["reward"]["reward"] or score not in range(8):
                raise ValueError("Reward disagrees with rubric decisions")
            answer = s["final_answer"] or ""
            row = dict(
                index=i,
                score=score,
                tokens=s["response_length"],
                capped=s["status"] == "truncated",
                final_chars=len(answer),
                earned=earned,
            )
            if key in panel["validation_central_item"]:
                focus = panel["validation_central_item"][key]
                if focus["rubric_sha256"] != hashlib.sha256(q["rubric"].encode()).hexdigest():
                    raise ValueError("Central rubric changed")
                row["central_points"] = earned.get(focus["index"], 0)
            rows[i] = row
            if i in indices or row.get("central_points") or score >= 3:
                write_once(
                    out / f"{run.name}-{i}.json",
                    dict(
                        prompt=s["prompt"],
                        final=answer,
                        rubric=q["rubric"],
                        reference=q["answer"],
                        decisions=decisions,
                        **row,
                    ),
                )
    if len(rows) != 640:
        raise ValueError("Incomplete response export")
    result = {}
    for j, key in enumerate(keys):
        group = [rows[i] for i in range(j * 8, j * 8 + 8)]
        q = summary["questions"][j]
        if (
            collections.Counter(x["score"] for x in group) != {float(k): v for k, v in q["reward_counts"].items()}
            or q["mean_reward"] != statistics.mean(x["score"] for x in group)
            or q["capped"] != sum(x["capped"] for x in group)
        ):
            raise ValueError("Native and reconstructed scores differ")
        result[key] = group
    return result


def summarize(groups, keys, validation):
    answers = [r for k in keys for r in groups[k]]
    scores = [int(x["score"]) for x in answers]
    positive = sum(x > 0 for x in scores)
    completed = [x for x in answers if not x["capped"]]
    result = dict(
        questions=len(keys),
        answers=len(answers),
        mean=statistics.mean(scores),
        total=sum(scores),
        scores_0_through_7=[scores.count(i) for i in range(8)],
        positive=positive,
        points_above_first=sum(scores) - positive,
        at_least_five=sum(x >= 5 for x in scores),
        all_zero_questions=sum(not any(x["score"] for x in groups[k]) for k in keys),
        caps=len(answers) - len(completed),
        completed_mean=statistics.mean(x["score"] for x in completed),
        empty=sum(not x["final_chars"] for x in answers),
        mean_tokens=statistics.mean(x["tokens"] for x in answers),
        median_tokens=statistics.median(x["tokens"] for x in answers),
        mean_final_chars=statistics.mean(x["final_chars"] for x in answers),
    )
    if validation:
        result.update(
            central_indices=[x["index"] for x in answers if x["central_points"]],
            central_points=sum(x["central_points"] for x in answers),
            central_questions=sum(any(x["central_points"] for x in groups[k]) for k in keys),
        )
    return result


def panel_changes(keys, before, after):
    """Always average all eight answers before computing any question-level statistic."""
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated question")
    changes = {}
    for k in keys:
        if len(before[k]) != 8 or len(after[k]) != 8:
            raise ValueError("Expected eight answers per arm")
        x, y = [statistics.mean(v["score"] for v in g[k]) for g in (before, after)]
        changes[k] = {"original": x, "trained": y, "change": y - x}
    return changes


def compare(panel, before, after, questions, exposure):
    result = {}
    for name in ("validation", "fit"):
        validation = name == "validation"
        keys = panel["keys"][name]
        changes = panel_changes(keys, before, after)
        papers = {questions[k]["paper_id"] for k in keys}
        if validation and len(papers) != 64:
            raise ValueError("Validation needs exactly 64 different papers")
        totals = [row["change"] for row in changes.values()]
        stats = dict(
            original=summarize(before, keys, validation),
            trained=summarize(after, keys, validation),
            distinct_papers=len(papers),
            change=statistics.mean(totals),
            improved=sum(d > 0 for d in totals),
            tied=totals.count(0),
            declined=sum(d < 0 for d in totals),
        )
        if validation:
            means = [{k: changes[k][s] for k in keys} for s in ("original", "trained")]
            stats["primary"] = paired_change(*means, seed=panel["screen_seed"], resamples=10000)
        else:
            exposed = [k for k in keys if exposure[k] > 0]
            stats["consumed_only"] = {
                s: statistics.mean(changes[k][s] for k in exposed) for s in ("original", "trained", "change")
            }
        for k in keys:
            changes[k].update(paper=questions[k]["paper_id"], optimizer_visits=0 if validation else exposure[k])
        result[name] = dict(stats=stats, by_question=changes)
    return result


def illustrative_indices(panel):
    fit_index = random.Random(panel["fit_seed"]).randrange(512, 640)
    return [*select_indices(panel).values(), fit_index]


def decode(panel, work, private, before, after):
    audit = read(EVIDENCE / "strategy_blind_review_20261219.json")
    if not audit["prior_to_unmask"] or audit["verified_reverse_order_pairs"] != 16:
        raise ValueError("Both blind reviews must be complete")
    order = read(private / "private-order.json")
    result = []
    indices = select_indices(panel)
    for j, (k, i) in enumerate(indices.items(), 1):
        examples = [read(work / f"{run}-{i}.json") for run in (BEFORE, AFTER)]
        first, second = [read(private / f"pass-{n}-pair-{pos:02}.json") for n, pos in ((1, j), (2, 17 - j))]
        a = order[k]
        if (
            first["A"] != examples[a]["final"]
            or first["B"] != examples[1 - a]["final"]
            or first != dict(second, A=second["B"], B=second["A"])
        ):
            raise ValueError("Audit pair differs from exported answers")
        result.append(
            dict(
                pair=j,
                index=i,
                question_key=k,
                first_A=("original", "trained")[a],
                scores=[g[k][i % 8]["score"] for g in (before, after)],
                central_points=[g[k][i % 8]["central_points"] for g in (before, after)],
            )
        )
    return result


def main(runs, private, work):
    audit = read(EVIDENCE / "strategy_blind_review_20261219.json")
    if len(audit["first"]) != 16 or len(audit["second"]) != 16:
        raise ValueError("Both masked readings are required")
    panel = read(EVIDENCE / "strategy_panels_20261213.json")
    startup = read(EVIDENCE / "strategy_after_startup_20261219.json")
    original, final = [read(runs / d / "screen-summary.json") for d in (BEFORE, AFTER)]
    if any(
        original[k] != final[k] for k in ("dataset_sha256", "judge_prompt_sha256", "judge_config_sha256", "sampling")
    ):
        raise ValueError("Nonmatching grading, questions or sampler")
    work.mkdir(exist_ok=True, parents=True, mode=0o700)
    examples = illustrative_indices(panel)
    before, after = [audit_rows(runs / d, panel, work, examples) for d in (BEFORE, AFTER)]
    questions = {question_key(q): q for q in read(runs / BEFORE / "input.json")["questions"]}
    result = compare(panel, before, after, questions, startup["fit_exposure"])
    result.update(
        proof_pairs=decode(panel, work, private, before, after),
        fit_example=examples[-1],
        original_responses_sha256=original["responses_sha256"],
        trained_responses_sha256=final["responses_sha256"],
    )
    write_once(EVIDENCE / "strategy_comparison_20261219.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("runs", "private", "work"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.runs, args.private, args.work)
