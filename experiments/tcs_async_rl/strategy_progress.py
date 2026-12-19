"""Read-only budget and training progress checks for the strategy pilot."""

import argparse
import collections
import json
import math
import statistics
from pathlib import Path

from experiments.tcs_async_rl.resource_guard import duration_seconds
from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.rl_inputs import read_bundle
from experiments.tcs_async_rl.strategy_checkpoint import read
from experiments.tcs_async_rl.strategy_efficiency import visits

HERE = Path(__file__).parent
TOTAL_SECONDS = 24 * 3600


def remaining_minutes(*elapsed):
    """Charge actual Slurm training time including startup and shutdown, once per job."""
    if not elapsed or any(type(t) is not int or t <= 0 for t in elapsed):
        raise ValueError("Need actual elapsed seconds for every allocation")
    return max(0, (TOTAL_SECONDS - sum(elapsed)) // 60)


def complete_passes(scan, questions):
    """Use all prefilter draws, including rejected groups. Never combine partial passes across restarts."""
    rows = scan["rows"]
    if scan["errors"] or scan["graded_answers"] != len(rows):
        raise ValueError("Reconcile native outcomes with archived grades first")
    for row in rows:
        if row["sample_index"] < 0 or row["sample_index"] // 8 != row["group_index"] or row["status"] not in ("completed", "truncated") or type(row["score"]) not in (int, float) or row["score"] not in range(8):
            raise ValueError("Invalid sample identity, generation status or raw rubric score")
    groups = collections.defaultdict(dict)
    for visit in visits(rows, {}, questions, allow_repeats=True):
        epoch = visit.index // len(questions)
        if visit.key in groups[epoch]:
            raise ValueError("Repeated question within one shuffled pass")
        groups[epoch][visit.key] = visit.scores
    return {i: group for i, group in groups.items() if group.keys() == questions.keys()}


def paired(questions, blocks, transform):
    """Question-weighted differences with a paired standard error clustered by paper."""
    deltas = {}
    for key in questions:
        scores = [statistics.mean(map(transform, block[key])) for block in blocks]
        deltas[key] = statistics.mean(scores[2:]) - statistics.mean(scores[:2])
    change = statistics.mean(deltas.values())
    residuals = collections.Counter()
    for key, value in deltas.items():
        residuals[questions[key]["paper_id"]] += value - change
    n = len(residuals)
    if n < 2:
        raise ValueError("Need multiple papers")
    se = math.sqrt(n / (n - 1) * sum(x**2 for x in residuals.values())) / len(deltas)
    return dict(change=change, paper_cluster_se=se, questions=len(deltas), papers=n)


def window(questions, blocks):
    if len(blocks) != 4:
        raise ValueError("Compare two passes with two earlier passes")
    hard = {k: q for k, q in questions.items() if q["difficulty"] == "hard"}
    reward = paired(hard, blocks, float)
    two_plus = paired(hard, blocks, lambda score: int(score >= 2))
    both_up = all(v["change"] > 0 for v in (reward, two_plus))
    above_noise = any(v["change"] > v["paper_cluster_se"] for v in (reward, two_plus))
    signal = "progress" if both_up and above_noise else ("mixed" if above_noise else "flat_or_noisy")
    return dict(signal=signal, raw_reward=reward, two_plus_fraction=two_plus)


def summarize(questions, scans):
    passes = {}
    current = next(reversed(scans))
    summary = []
    for run, scan in scans.items():
        for epoch, group in complete_passes(scan, questions).items():
            if passes and epoch <= max(passes):
                raise ValueError("Pass IDs overlap or run backwards across checkpoints")
            passes[epoch] = group
            entry = dict(run=run, pass_index=epoch)
            for difficulty in ("hard", "medium"):
                scores = [s for k, values in group.items() if questions[k]["difficulty"] == difficulty for s in values]
                if scores:
                    entry[difficulty] = dict(
                        answers=len(scores),
                        raw_reward=statistics.mean(scores),
                        two_plus_fraction=sum(s >= 2 for s in scores) / len(scores),
                        five_plus_fraction=sum(s >= 5 for s in scores) / len(scores),
                    )
            summary.append(entry)
    indices = list(passes)
    looks = []
    for end in range(4, len(indices) + 1):
        if summary[end - 2]["run"] == current:
            keys = indices[end - 4 : end]
            looks.append(dict(passes=keys, **window(questions, [passes[i] for i in keys])))
    if len(looks) >= 2 and all(x["signal"] == "flat_or_noisy" for x in looks[-2:]):
        action = "review_for_early_save"
    elif looks and looks[-1]["signal"] == "progress":
        action = "check_proofs_and_operational_gates"
    else:
        action = "insufficient_evidence_to_extend"
    return dict(
        passes=summary,
        current_run=current,
        windows=looks,
        action=action,
        limit="Training only. Overlapping windows and one seed. No inference about transfer or authorization to submit.",
    )


def review(paths):
    config = read(HERE / "rl_strategy_bedrock_v1.json")
    rows, _ = read_bundle(
        paths[0].parents[1] / "input.json",
        expected_sha256=config["dataset_sha256"],
        training=read(HERE / config["training_config"]),
        contract=config["dataset_contract"],
    )
    questions = {question_key(q): q for q in rows}
    scans = {}
    hashes = {}
    charged = {}
    finished = True
    for i, path in enumerate(paths, 1):
        name = path.parents[1].name
        if name != f"strategy-rl-bedrock-v{i}" or path.name != "all-completed.json":
            raise ValueError("Supply one chronological generation scan per training run")
        if file_sha256(path.parents[1] / "input.json") != config["dataset_sha256"]:
            raise ValueError("Training inputs differ")
        run = path.parents[1]
        state = read(run / "handoff-state.json")
        job = read(run / "submission.json")["job_id"]
        if state["job_id"] != job or job in charged or not finished:
            raise ValueError("Training job ownership or order differs")
        finished = state["phase"] == "finished"
        charged[job] = duration_seconds(state["scheduler"]["elapsed"])
        hashes[name] = file_sha256(path)
        scans[name] = read(path)
    return {
        **summarize(questions, scans),
        "scan_hashes": hashes,
        "allocation_seconds": charged,
        "remaining_whole_minutes_after_finalization": remaining_minutes(*charged.values()) if finished else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", nargs="+", type=Path, help="RUN/REVIEW/all-completed.json for each attempt in order")
    args = parser.parse_args()
    print(json.dumps(review([p.resolve() for p in args.scans]), indent=2, allow_nan=False))
