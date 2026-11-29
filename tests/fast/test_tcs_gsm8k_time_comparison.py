import copy
import datetime
import unittest

from experiments.tcs_async_rl.gsm8k_time_comparison import (
    allocation_clock,
    join_evaluation_times,
    select_time_points,
)


class GsmTimeComparisonTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime.datetime(2026, 11, 27, 9, tzinfo=datetime.UTC)
        self.end = self.start + datetime.timedelta(seconds=600)
        self.summaries = [
            {"optimizer_updates": step, "answers": 2, "correct": sum(scores.values()),
             "accuracy": sum(scores.values()) / 2, "scores": scores}
            for step, scores in [(0, {"a": 0, "b": 1}), (20, {"a": 1, "b": 1})]
        ]
        self.events = [
            {"timestamp": (self.start + datetime.timedelta(seconds=seconds)).isoformat(),
             "type": "metric", "rollout_id": None, "metrics": {
                 "eval/gsm8k": accuracy, "eval/gsm8k/num_training_samples": 2,
                 "eval/gsm8k/weight_version/min": version, "eval/gsm8k/weight_version/max": version,
                 "eval/gsm8k/weight_version/mean": version,
                 "eval/gsm8k/weight_version/mixed_version_ratio": 0,
                 "eval/step": version - 1 if version else 0}}
            for version, seconds, accuracy in [(20, 500, 1.0), (0, 100, .5)]
        ]

    def test_cluster_clock_and_unordered_event_join_preserve_true_updates(self):
        scheduler = {"state": "COMPLETED", "exit_code": "0:0", "elapsed": "00:10:00",
                     "start_cluster_time": "2026-11-27T03:00:00", "end_cluster_time": "2026-11-27T03:10:00"}
        start, end, elapsed = allocation_clock(scheduler, "America/Chicago")
        self.assertEqual((start, end, elapsed), (self.start, self.end, 600))
        points = join_evaluation_times(self.summaries, self.events, start, end, 8)
        self.assertEqual([(p["optimizer_updates"], p["elapsed_seconds"]) for p in points], [(0, 100), (20, 500)])
        self.assertAlmostEqual(points[1]["gpu_hours"], 500 * 8 / 3600)

    def test_rejects_wrong_step_probability_weight_version_or_time(self):
        for key, value in [("eval/step", 20), ("eval/gsm8k", .5),
                           ("eval/gsm8k/weight_version/max", 21),
                           ("eval/gsm8k/weight_version/mixed_version_ratio", .5)]:
            events = copy.deepcopy(self.events)
            events[0]["metrics"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                join_evaluation_times(self.summaries, events, self.start, self.end, 8)
        events = copy.deepcopy(self.events)
        events[0]["timestamp"] = (self.end + datetime.timedelta(seconds=1)).isoformat()
        with self.assertRaisesRegex(ValueError, "outside"):
            join_evaluation_times(self.summaries, events, self.start, self.end, 8)

    def test_equal_budget_never_borrows_future_accuracy_or_selects_by_score(self):
        reference = [{"elapsed_seconds": 60, "accuracy": .99}, {"elapsed_seconds": 110, "accuracy": .01}]
        cispo = [{"elapsed_seconds": 95, "accuracy": .5}]
        selected = select_time_points(reference, cispo, 100)
        self.assertEqual(selected["latest_evaluations_within_common_budget"]["reference"]["elapsed_seconds"], 60)
        self.assertEqual(selected["nearest_reference_evaluation_to_cispo_endpoint"]["elapsed_seconds"], 110)
        self.assertEqual(selected["nearby_reference_over_common_budget_seconds"], 10)
        self.assertEqual(selected["nearby_time_gap_seconds"], 15)


if __name__ == "__main__":
    unittest.main()
