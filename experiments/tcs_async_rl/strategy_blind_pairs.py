"""Prepare the two score-free reading orders for the frozen strategy validation audit."""

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.strategy_checkpoint import read
from experiments.tcs_async_rl.strategy_pilot import HERE, write_once


def select_indices(plan):
    """Continue the question selection RNG, drawing one shared answer position per paper."""
    validation = plan["keys"]["validation"]
    rng = random.Random(plan["screen_seed"])
    keys = rng.sample(sorted(validation), 16)
    if keys != plan["blind_pairs"] or len(set(validation)) != 64:
        raise ValueError("Unexpected validation selection")
    return {key: validation.index(key) * 8 + rng.randrange(8) for key in keys}


def selected_answers(directory, iteration, plan, selection):
    """Read only the final text into the audit. Never substitute an answer for a cap or an empty final."""
    summary = read(directory / "screen-complete.json")
    if (
        summary["optimizer_updates"] != 0
        or summary["checkpoint_rollout_id"] != iteration
        or summary["answers"] != 640
        or summary["samples_per_question"] != 8
        or summary["publication"]["matches_source"] is not True
        or summary["dataset_sha256"] != plan["bundles"]["screen"]["sha256"]
        or file_sha256(directory / "input.json") != summary["dataset_sha256"]
    ):
        raise ValueError("Incomplete or mismatched strategy screen")
    path = directory / "rollout_data" / Path(summary["responses"]).name
    if file_sha256(path) != summary["responses_sha256"]:
        raise ValueError("Screen responses changed")
    order = plan["keys"]["validation"] + plan["keys"]["fit"]
    answers, seen = {}, set()
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            index = row["index"]
            key = row["metadata"]["question_key"]
            if index in seen or not 0 <= index < 640 or key != order[index // 8]:
                raise ValueError("Duplicate or misplaced answer")
            seen.add(index)
            if selection.get(key) == index:
                answers[key] = row["final_answer"] or ""
    if len(seen) != 640 or answers.keys() != selection.keys():
        raise ValueError("Missing pinned answers")
    return answers


def blind_orders(questions, plan, arms, flips):
    pairs = []
    for key in plan["blind_pairs"]:
        row = questions[key]
        focus = plan["validation_central_item"][key]
        if hashlib.sha256(row["rubric"].encode()).hexdigest() != focus["rubric_sha256"]:
            raise ValueError("Changed central rubric")
        i = flips[key]
        pairs.append(
            {
                "question": row["problem"],
                "reference": row["answer"],
                "rubric": row["rubric"],
                "central_item": focus["index"],
                "A": arms[i][key],
                "B": arms[1 - i][key],
            }
        )
    return pairs, [{**pair, "A": pair["B"], "B": pair["A"]} for pair in reversed(pairs)]


def prepare(runs, output):
    plan = read(HERE / "evidence/strategy_panels_20261213.json")
    selection = select_indices(plan)
    baseline = runs / "strategy-before-bedrock-v1"
    final = runs / "strategy-after-bedrock-v1"
    iteration = read(HERE / "checkpoint_screen_strategy_after_bedrock_v1.json")["resume"]["iteration"]
    arms = [selected_answers(baseline, -1, plan, selection), selected_answers(final, iteration, plan, selection)]
    questions = {question_key(row): row for row in read(baseline / "input.json")["questions"]}
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Keep presentation order private and stable on retries. Never put the mapping in a reading packet.
    key_path = output / "private-order.json"
    if not key_path.exists():
        rng = random.SystemRandom()
        write_once(key_path, {key: rng.randrange(2) for key in selection})
    flips = read(key_path)
    if flips.keys() != selection.keys() or any(v not in (0, 1) for v in flips.values()):
        raise ValueError("Invalid saved order")
    for number, packet in enumerate(blind_orders(questions, plan, arms, flips), 1):
        for i, pair in enumerate(packet, 1):
            write_once(output / f"pass-{number}-pair-{i:02}.json", pair)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.runs, args.output)
