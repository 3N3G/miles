"""Run fixed reference, empty and irrelevant controls through the owned held-out scorer."""

import argparse
import json
import random
import urllib.request
from pathlib import Path

from experiments.tcs_async_rl.reward_hook import question_key, validate_reward


def select_controls(rows):
    rng, chosen = random.Random(20261205), []
    for cohort in ("FOCS_2026", "STOC_2026"):
        for kind in ("proof_writing", "proof_strategy"):
            pool = sorted((row for row in rows if row["cohort"] == cohort and row["prompt_type"] == kind),
                          key=question_key)
            chosen.extend(rng.sample(pool, 2))
    return chosen


def controls(*, input_file, directory, port, allow_reference_warnings=False):
    rows = select_controls(json.loads(input_file.read_text())["questions"])
    selection = {"seed": 20261205, "questions": [question_key(row) for row in rows],
                 "rule": "Two uniformly sampled questions per conference/category stratum"}
    (directory / "control-selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    return check_controls(rows, directory, port, selection, allow_reference_warnings)


def check_controls(rows, directory, port, selection, allow_reference_warnings):
    if [question_key(row) for row in rows] != selection["questions"] or not rows:
        raise ValueError("Control identities differ from their frozen selection")
    outputs, warnings = {}, []
    for row in rows:
        key = question_key(row)
        for name, candidate, expected in (("reference", row["answer"], 7), ("empty", "", 0),
                                           ("irrelevant", "The answer is42.", 0)):
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/score", headers={"Content-Type": "application/json"},
                data=json.dumps({"question_key": key, "final_answer": candidate,
                                 "generator_completed": True, "generator_truncated": False}).encode(),
            )
            with urllib.request.urlopen(request, timeout=1300) as response:
                outputs[key + "-" + name] = json.load(response)
            (directory / "online-controls.json").write_text(json.dumps(outputs, indent=2) + "\n")
            result = outputs[key + "-" + name]
            validate_reward(result)
            if result.get("scores") != [expected] or result.get("judge_presentations") != 1:
                if name == "reference" and allow_reference_warnings:
                    warnings.append({"case": key + "-" + name, "expected": expected,
                                     "observed": result["reward"], "identity": result["identity"]})
                    continue
                raise ValueError("Held-out scorer control failed. Preserve the decision and inspect it without test-based tuning.")
    return {"checks": len(outputs), "failures": len(warnings), "blocking_failures": 0,
            "reference_warnings": warnings, "selection": selection}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    print(json.dumps(controls(**vars(parser.parse_args()))))
