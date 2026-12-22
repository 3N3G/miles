import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from experiments.tcs_async_rl.stitch_history import (
    AXIS, assemble, audit_rows, checked_prefix, lineage, publish, sha256, verify_native,
)
from experiments.tcs_async_rl.strategy_history import check_rows, verify_panels


def point(step, reward=3):
    return {"audit/optimizer_step": step, "audit/train/pg_loss": .1,
            "audit/rollout/episode_raw_reward": reward}


class StitchHistoryTests(unittest.TestCase):
    def test_strategy_stitch_requires_every_native_metric_and_both_coordinates(self):
        metric = {"optimizer_step": 0, "rollout/episode_raw_reward": 2, "train/ess_ratio": 0.99}
        row = {**{"audit/" + k: v for k, v in metric.items()}, AXIS: 1, "return/train": 2}
        with patch("experiments.tcs_async_rl.strategy_history.PLOTS", {
            "return/train": ("audit/rollout/episode_raw_reward",),
        }):
            self.assertEqual(check_rows([row], [metric]), 3)
            for key in (AXIS, "audit/train/ess_ratio", "return/train"):
                with self.assertRaises(ValueError):
                    check_rows([{**row, key: 0}], [metric])

    def test_strategy_workspace_requires_prior_metrics_and_allows_sparse_new_series(self):
        chart = {"config": {"xAxis": AXIS, "metrics": ["return/train", "return/trailing_10_updates"]}}
        spec = {"section": {
            "runSets": [{"search": {"query": "combined"}}],
            "panelBankConfig": {"sections": [{"panels": [chart]}]},
        }}
        rows = [{"return/train": 2}, {"return/train": 1, "return/trailing_10_updates": 1.5}]
        counts = verify_panels(spec, rows, "combined", ["return/train"])
        self.assertEqual(counts, {"return/train": 2, "return/trailing_10_updates": 1})
        with self.assertRaises(ValueError):
            verify_panels(spec, rows, "different", ["return/train"])
        with self.assertRaises(ValueError):
            verify_panels(spec, rows, "combined", ["policy/entropy"])
        chart["config"]["xAxis"] = "_step"
        with self.assertRaises(ValueError):
            verify_panels(spec, rows, "combined", ["return/train"])

    def test_resume_chain_cuts_discarded_parent_updates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, config in [("parent", {}), ("child", {"resume": {"source_run": "parent", "iteration": 1}})]:
                (root / name).mkdir()
                (root / name / "approved-config.json").write_text(json.dumps(config))
            segments = lineage(root, "child", 3)
            self.assertEqual([(s["first_step"], s["last_saved_step"]) for s in segments], [(0, 1), (2, 3)])
            exports = {"parent": {"url": "parent", "history": [point(i) for i in range(4)]},
                       "child": {"url": "child", "history": [point(2, 5), point(3, 6)]}}
            rows, discarded = assemble(segments, exports)
            self.assertEqual([r[AXIS] for r in rows], [1, 2, 3, 4])
            self.assertEqual([r["return/train"] for r in rows], [3, 3, 5, 6])
            self.assertEqual([r["optimizer_step"] for r in discarded], [2, 3])
            self.assertNotIn("policy/entropy", rows[0])

    def test_audit_ignores_original_merged_history_and_rejects_duplicates(self):
        self.assertEqual(audit_rows([{"_step": 100, "rollout/step": 1}, point(0)]), {0: point(0)})
        with self.assertRaises(ValueError):
            audit_rows([point(0), point(0)])
        with self.assertRaises(ValueError):
            audit_rows([point(0, float("nan"))])

    def test_missing_saved_coordinate_is_rejected(self):
        segments = [{"source_run": "x", "first_step": 0, "last_saved_step": 1}]
        with self.assertRaises(ValueError):
            assemble(segments, {"x": {"url": "x", "history": [point(0)]}})

    def test_recovery_never_accepts_a_wrong_or_reordered_prefix(self):
        expected = [{**point(i), AXIS: i + 1} for i in range(3)]
        self.assertEqual(checked_prefix(expected[:2], expected), 2)
        with self.assertRaises(ValueError):
            checked_prefix([expected[1]], expected)
        with self.assertRaises(ValueError):
            checked_prefix([{**expected[0], "audit/train/pg_loss": .2}], expected)

    def test_native_verification_requires_actual_optimizer_and_reward(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, metrics in [("actor_cell00000_rank00000.jsonl", {"train/pg_loss": .1}),
                                  ("rollout_executor.jsonl", {"rollout/episode_raw_reward": 3})]:
                event = {"type": "metric", "rollout_id": 0, "metrics": metrics}
                (root / name).write_text(json.dumps(event) + "\n")
            self.assertEqual(verify_native([point(0)], root)["native_scalars_checked"], 2)
            with self.assertRaises(ValueError):
                verify_native([point(0, 4)], root)

    def test_completed_upload_recovery_reads_without_resending(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [{**point(0), AXIS: 1}]
            for name, value in [("history.json", rows), ("lineage.json", []), ("native-verification.json", {})]:
                (root / name).write_text(json.dumps(value))
            identity = {"history_sha256": sha256(root / "history.json"),
                        "lineage_sha256": sha256(root / "lineage.json"),
                        "native_verification_sha256": sha256(root / "native-verification.json"),
                        "rows": 1, "run_path": "geney/tcs-async-rl/example"}
            for name in ["wandb-pending.json", "wandb-upload-complete.json"]:
                (root / name).write_text(json.dumps(identity))
            sdk = MagicMock()
            remote = sdk.Api.return_value.run.return_value
            remote.state, remote.url = "finished", "https://example.invalid/finished"
            remote.scan_history.return_value = rows
            with patch.dict("sys.modules", {"wandb": sdk}):
                receipt = publish(root, "example", recover=True)
            self.assertEqual(receipt["verified_points"], 1)
            sdk.init.assert_not_called()


if __name__ == "__main__":
    unittest.main()
