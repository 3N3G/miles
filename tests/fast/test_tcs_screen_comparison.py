import copy
import unittest

from experiments.tcs_async_rl.compare_screens import compare, paired_question_intervals


def screen(checkpoint, score):
    return {
        "checkpoint_rollout_id": checkpoint,
        "optimizer_updates": 0,
        "grade_method": "reference_guided",
        "judge_reasoning_effort": "high",
        "dataset_sha256": "same-data",
        "judge_prompt_sha256": "same-prompt",
        "judge_config_sha256": "same-config",
        "sampling": {"seed": 20261124, "max_new_tokens": 90000},
        "answers": 384,
        "questions": [
            {
                "question_key": f"q{index}",
                "paper_id": f"p{index}",
                "difficulty": "easy" if index < 6 else "medium",
                "answers": 32,
                "reward_counts": {str(score): 32},
                "mean_reward": score,
                "full_credit": 32 if score == 7 else 0,
                "capped": 0,
                "mean_response_tokens": 100,
            }
            for index in range(12)
        ],
    }


class ScreenComparisonTests(unittest.TestCase):
    def test_question_bootstrap_preserves_pairing_with_heterogeneous_baselines(self):
        before, after = screen(136, 0), screen(140, 0)
        for index, (a, b) in enumerate(zip(before["questions"], after["questions"], strict=True)):
            first, last = index % 6, index % 6 + 1
            a.update(mean_reward=first, reward_counts={str(first): 32})
            b.update(mean_reward=last, reward_counts={str(last): 32})
        after["questions"].reverse()
        result = paired_question_intervals(compare(before, after), seed=20261130, resamples=10000)
        for values in result["by_difficulty"].values():
            self.assertEqual(values["mean_reward"]["change"], 1)
            self.assertEqual(values["mean_reward"]["paired_question_bootstrap_95_interval"], [1, 1])
            self.assertEqual(values["mean_reward"]["questions"], 6)
        self.assertFalse(result["training_seed_uncertainty_measured"])

    def test_question_bootstrap_reports_fractions_and_keeps_exact_zero_control(self):
        before, after = screen(136, 6), screen(140, 7)
        for a, b in zip(before["questions"], after["questions"], strict=True):
            a["capped"], b["capped"] = 4, 8
        result = paired_question_intervals(compare(before, after), seed=20261130, resamples=500)
        for values in result["by_difficulty"].values():
            self.assertEqual(values["full_credit_fraction"]["change"], 1)
            self.assertEqual(values["cap_fraction"]["paired_question_bootstrap_95_interval"], [0.125, 0.125])
        unchanged = screen(140, 6)
        result = paired_question_intervals(compare(screen(136, 6), unchanged), seed=20261130, resamples=500)
        for values in result["by_difficulty"].values():
            for value in values.values():
                self.assertEqual(value["paired_question_bootstrap_95_interval"], [0, 0])

    def test_question_bootstrap_requires_a_pair_and_explicit_valid_parameters(self):
        with self.assertRaisesRegex(ValueError, "two complete"):
            paired_question_intervals(compare(screen(136, 1)), seed=20261130, resamples=10000)
        pair = compare(screen(136, 1), screen(140, 2))
        for seed, count in [(None, 10000), (20261130, None), (True, 10000), (20261130, 0)]:
            with self.assertRaisesRegex(ValueError, "explicit integer"):
                paired_question_intervals(pair, seed=seed, resamples=count)

    def test_pairs_by_question_identity_and_keeps_difficulties_separate(self):
        before, after = screen(108, 1), screen(120, 2)
        after["questions"].reverse()
        result = compare(before, after)
        self.assertTrue(result["paired"])
        self.assertEqual([row["change_mean_reward"] for row in result["questions"]], [1] * 12)
        self.assertEqual(result["by_difficulty"]["medium"]["answers_per_checkpoint"], 192)
        self.assertIsNone(compare(before)["by_difficulty"]["easy"]["after_mean_reward"])

    def test_rejects_a_changed_grader_or_wrong_checkpoint_instead_of_calling_it_learning(self):
        before = screen(108, 1)
        for key in ("judge_prompt_sha256", "judge_config_sha256", "dataset_sha256", "sampling"):
            after = screen(120, 2)
            after[key] = "different"
            with self.assertRaises(ValueError):
                compare(before, after)
        with self.assertRaises(ValueError):
            compare(before, screen(108, 2))

    def test_rejects_incomplete_or_duplicated_question_groups_and_inconsistent_scores(self):
        original = screen(108, 1)
        broken = []
        value = copy.deepcopy(original)
        value["questions"][0]["reward_counts"] = {"1": 31}
        broken.append(value)
        value = copy.deepcopy(original)
        value["questions"][0]["mean_reward"] = 7
        broken.append(value)
        value = copy.deepcopy(original)
        value["questions"][0] = value["questions"][1]
        broken.append(value)
        for value in broken:
            with self.assertRaises(ValueError):
                compare(value)


if __name__ == "__main__":
    unittest.main()
