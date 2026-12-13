import unittest

from experiments.tcs_async_rl.strategy_efficiency import (
    Visit,
    estimate_cadence,
    preview,
    split_check,
    summarize,
    visits,
)


def answers(index, key, scores):
    return [
        {
            "sample_index": index * 8 + i,
            "group_index": index,
            "question_key": key,
            "score": score,
            "response_length": 10,
        }
        for i, score in enumerate(scores)
    ]


class StrategyEfficiencyTests(unittest.TestCase):
    def test_sample_order_and_complete_vs_consumed_inventory(self):
        scores = [0, 2, 0, 0, 0, 1, 0, 0]
        rows = answers(0, "a", scores) + answers(1, "b", [0] * 8) + answers(2, "c", [1])
        records = visits(rows[::-1], {0: {"a": {"scores": scores}}}, {"a", "b", "c"})
        report = summarize(records)
        self.assertEqual(report["tokens"], 160)
        self.assertEqual(report["rejected_tokens"], 80)
        self.assertEqual(report["consumed_varied_2_plus"], 1)
        self.assertEqual(report["consumed_varied_3_plus"], 0)
        result = split_check(records, {"a": "p", "b": "p"}, repeats=10)
        self.assertEqual(result["varied_difference"], 1)
        self.assertEqual(result["first_four_varied_and_max_ge_2"]["last_four_promising"], 0)

    def test_reject_duplicate_missing_or_inconsistent_scores(self):
        rows = answers(0, "a", [0] * 7 + [1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            visits([*rows, rows[0]], {}, {"a"})
        with self.assertRaisesRegex(ValueError, "Consumed group"):
            visits(rows, {0: {"a": {"scores": [0] * 8}}}, {"a"})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            visits(rows[:-1], {0: {}}, {"a"})
        with self.assertRaisesRegex(ValueError, "real, finite"):
            visits(answers(0, "a", [None] * 8), {}, {"a"})

    def test_history_ignores_constant_and_filtered_groups_and_separates_whole_papers(self):
        questions = {
            key: {"prompt_type": "proof_strategy", "difficulty": "hard", "paper_id": paper, "problem": key}
            for key, paper in zip("abcdefghi", "abcddefgg", strict=True)
        }
        records = [
            Visit(0, "a", (0, 0, 0, 0, 0, 0, 2, 0), 10, True),
            Visit(1, "b", (3,) * 8, 10, True),
            Visit(2, "c", (7,) * 7 + (2,), 10, False),
        ]
        splits, count = preview(questions, {"e"}, set("abcd"), records, panel_size=2)
        self.assertEqual(count, 2)
        self.assertEqual(splits["history"], ["a"])
        self.assertEqual({questions[k]["paper_id"] for k in splits["validation"]}, {"f", "g"})
        self.assertIn(splits["fresh"][0], {"e", "f"})

    def test_preview_scenarios_preserve_group_size_and_cap_concurrency(self):
        runtime = {
            "updates": 8,
            "trainer_wait_seconds": 24000,
            "trainer_active_seconds": 12000,
            "engine_request_limit": 64,
            "full_context_requests_per_engine": 58,
            "engine_token_capacity": [5732351] * 3,
        }
        args = {"n_samples_per_prompt": 8, "global_batch_size": 256}
        records = [Visit(0, "a", (1, 2) * 4, 360000, True), Visit(1, "b", (0,) * 8, 360000, False)]
        result = estimate_cadence(args, runtime, 288000000, records)
        proposed = result["proposed_override_preview"]
        self.assertEqual(proposed["global_batch_size"], 128)
        self.assertEqual(proposed["rollout_batch_size"], 16)
        self.assertEqual(proposed["async_max_concurrent_samples"], 168)
        self.assertEqual(proposed["sglang_max_running_requests"], 56)
        self.assertEqual(result["scenarios"][0]["steady_minutes_at_full_overlap"], 24)
        self.assertEqual(args["global_batch_size"], 256)
