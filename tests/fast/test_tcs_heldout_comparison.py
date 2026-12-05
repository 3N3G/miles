import copy
import unittest

from experiments.tcs_async_rl.heldout_comparison import (
    compare,
    paired_paper_interval,
    score_histogram,
    validate_arm,
)
from experiments.tcs_async_rl.reward_hook import question_key


class HeldoutComparisonTests(unittest.TestCase):
    def test_paper_blocks_keep_opposite_changes_in_the_same_paper_together(self):
        rows = [{"cohort": "FOCS_2026", "paper_id": paper,
                 "before": {"mean_reward": 3}, "after": {"mean_reward": 3 + change}}
                for paper, change in [("a", 1), ("a", -1), ("b", 2), ("b", -2)]]
        result = paired_paper_interval(rows, metric="normalized_score", seed=1, resamples=200)
        self.assertEqual(result["papers"], 2)
        self.assertEqual(result["questions"], 4)
        self.assertEqual(result["change"], 0)
        self.assertEqual(result["paired_paper_bootstrap_95_interval"], [0, 0])

    def test_bootstrap_preserves_conferences_and_weights_questions_not_papers(self):
        rows = [{"cohort": cohort, "paper_id": paper, "before": {"mean_reward": 3},
                 "after": {"mean_reward": 3 + change}}
                for cohort, paper, change in [("FOCS", "a", 1), ("FOCS", "a", 1),
                                              ("FOCS", "b", -1), ("STOC", "c", 2)]]
        result = paired_paper_interval(rows, metric="normalized_score", seed=2, resamples=1000)
        self.assertAlmostEqual(result["change"], 0.75 / 7)
        self.assertEqual(result["conference_clusters"], {"FOCS": 2, "STOC": 1})
        lower, upper = result["paired_paper_bootstrap_95_interval"]
        self.assertAlmostEqual(lower, 0)
        self.assertAlmostEqual(upper, 1.2 / 7)

    def fixture(self):
        source = [{"problem": str(i), "answer": "reference", "rubric": "1. [7 pts] proof",
                   "paper_id": str(i), "difficulty": "hard", "cohort": "FOCS" if i < 60 else "STOC",
                   "prompt_type": "proof_writing" if i % 2 else "proof_strategy"} for i in range(120)]
        questions = {question_key(row): row for row in source}
        summary = {"optimizer_updates": 0, "answers": 960, "evaluation_split": "held_out_test",
                   "grade_method": "reference_guided", "judge_reasoning_effort": "high",
                   "checkpoint_rollout_id": -1, "dataset_sha256": "pinned", "judge_prompt_sha256": "prompt",
                   "judge_config_sha256": "config", "sampling": {"n_samples_per_eval_prompt": 8},
                   "questions": [{"question_key": key, "paper_id": row["paper_id"],
                                  "difficulty": row["difficulty"], "prompt_type": row["prompt_type"],
                                  "answers": 8, "reward_counts": {"7.0": 8}, "mean_reward": 7,
                                  "zero": 0, "full_credit": 8, "capped": 0, "mean_response_tokens": 100}
                                 for key, row in questions.items()]}
        return source, questions, summary

    def test_incomplete_duplicate_and_inconsistent_histograms_are_not_results(self):
        _, questions, summary = self.fixture()
        validate_arm(summary, questions)
        for mutate in [lambda d: d.update(optimizer_updates=1),
                       lambda d: d["questions"].pop(),
                       lambda d: d["questions"][0].update(mean_reward=6),
                       lambda d: d["questions"][0].update(reward_counts={"7": 2, "7.0": 8})]:
            bad = copy.deepcopy(summary)
            mutate(bad)
            with self.assertRaises(ValueError):
                validate_arm(bad, questions)

    def test_changed_judge_and_wrong_restoration_block_the_comparison(self):
        source, _, before = self.fixture()
        after = copy.deepcopy(before)
        after["checkpoint_rollout_id"] = 22
        after["judge_config_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "grading"):
            compare(before, after, {"questions": source})
        after["judge_config_sha256"] = before["judge_config_sha256"]
        after["checkpoint_rollout_id"] = 21
        with self.assertRaisesRegex(ValueError, "actual22"):
            compare(before, after, {"questions": source})
        histogram = score_histogram([{"before": {"reward_counts": {"0.5": 3, "7": 5}}}], "before")
        self.assertEqual(sum(histogram.values()), 8)
        self.assertEqual(histogram["0.5"], 3)


if __name__ == "__main__":
    unittest.main()
