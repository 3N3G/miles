"""Read every matched-screen answer and real rubric receipt, without new inference."""

import argparse
import collections
import gzip
import json
import statistics
from pathlib import Path

from experiments.tcs_async_rl.diagnose_rl import judge_receipts
from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rubric_judge import rubric_items


def condition_summary(rows):
    return {
        "answers": len(rows),
        "mean_score": statistics.mean(row["reward"] for row in rows) if rows else None,
        "full_credit": sum(row["reward"] == 7 for row in rows),
        "zero": sum(row["reward"] == 0 for row in rows),
        "empty_final": sum(row["empty_final"] for row in rows),
        "capped": sum(row["status"] == "truncated" for row in rows),
        "mean_tokens": statistics.mean(row["response_tokens"] for row in rows) if rows else None,
    }


def phase_details(directory):
    complete = json.loads((directory / "screen-complete.json").read_text())
    summary = json.loads((directory / "screen-summary.json").read_text())
    questions = {question_key(q): q for q in json.loads((directory / "input.json").read_text())["questions"]}
    rows, cached = [], {}
    source = directory / "rollout_data" / Path(complete["responses"]).name
    with gzip.open(source, "rt") as stream:
        for line in stream:
            sample = json.loads(line)
            key = sample["metadata"]["question_key"]
            identity = (key, sample["judge_identity"])
            if identity not in cached:
                cached[identity] = judge_receipts(directory, questions[key], sample)
            verdict = cached[identity]
            assert sample["reward"]["reward"] == statistics.mean(verdict["order_scores"])
            rows.append({"sample_index": sample["index"], "question_key": key,
                         "difficulty": questions[key]["difficulty"],
                         "reward": sample["reward"]["reward"], "status": sample["status"],
                         "response_tokens": sample["response_length"],
                         "empty_final": not bool(sample["final_answer"]),
                         "judge_items": verdict["candidate_decisions"][0]})
    assert len(rows) == len({row["sample_index"] for row in rows}) == 384
    by_question = {}
    for q in summary["questions"]:
        key = q["question_key"]
        group = [row for row in rows if row["question_key"] == key]
        assert len(group) == 32 and statistics.mean(row["reward"] for row in group) == q["mean_reward"]
        items = dict(rubric_items(questions[key]["rubric"]))
        counts = collections.Counter(item["item"] for row in group for item in row["judge_items"] if item["satisfied"])
        assert sum(counts[index] * weight for index, weight in items.items()) / 32 == q["mean_reward"]
        by_question[key] = {
            "paper_id": q["paper_id"], "difficulty": q["difficulty"], **condition_summary(group),
            "within_question_variance_max_reward_one": statistics.pvariance(row["reward"] / 7 for row in group),
            "completed": condition_summary([row for row in group if row["status"] == "completed"]),
            "capped_outcomes": condition_summary([row for row in group if row["status"] == "truncated"]),
            "item_satisfied_counts": {index: counts[index] for index in items}, "item_weights": items,
        }
    by_difficulty = {}
    for difficulty in ("easy", "medium"):
        group = [row for row in rows if row["difficulty"] == difficulty]
        qs = [q for q in by_question.values() if q["difficulty"] == difficulty]
        by_difficulty[difficulty] = {
            **condition_summary(group),
            "completed": condition_summary([row for row in group if row["status"] == "completed"]),
            "capped_outcomes": condition_summary([row for row in group if row["status"] == "truncated"]),
            "mean_completed_only_question_score": statistics.mean(q["completed"]["mean_score"] for q in qs),
            "mean_within_question_variance_max_reward_one": statistics.mean(q["within_question_variance_max_reward_one"] for q in qs),
        }
    return {"answers": len(rows), "real_grade_receipts_verified": True, "rows": rows,
            "by_question": by_question, "by_difficulty": by_difficulty,
            "limit": "Completed-only groups differ between phases. Their means are descriptive, not an untreated control."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"before": phase_details(args.before), "after": phase_details(args.after),
              "new_inference_or_judge_calls": 0}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({phase: values["by_difficulty"] for phase, values in result.items() if phase != "new_inference_or_judge_calls"}))
