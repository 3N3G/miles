import ast
import copy
import gzip
import json
import math
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.tcs_async_rl import cap_penalty
from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.gsm8k_group_audit import production_helpers
from experiments.tcs_async_rl.native_metrics import CURATED_METRICS, read_native_metrics, training_log_config
from experiments.tcs_async_rl.rl_smoke import resolved_args
from miles.utils.types import Sample

ROOT = Path(__file__).resolve().parents[2]


def arguments(**overrides):
    return SimpleNamespace(
        **{
            "advantage_estimator": "grpo",
            "rewards_normalization": True,
            "grpo_std_normalization": True,
            "normalize_advantages": False,
            "reward_key": "reward",
            "n_samples_per_prompt": 32,
            "rollout_batch_size": 1,
            "global_batch_size": 32,
            "wandb_always_use_train_step": True,
            "custom_reward_post_process_path": cap_penalty.POST_PROCESS_PATH,
            "custom_rollout_log_function_path": cap_penalty.LOG_PATH,
            **overrides,
        }
    )


def sample(index, score, capped=False, *, group=0, length=1):
    return Sample(
        index=index,
        group_index=group,
        reward={"reward": score, "generator_truncated": float(capped)},
        status=Sample.Status.TRUNCATED if capped else Sample.Status.COMPLETED,
        metadata={"question_key": f"question-{group}", "preserved": True},
        tokens=[1, 2],
        response_length=length,
        response="</think>Answer",
        prompt="Question",
    )


class CapPenaltyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the actual production pure functions without Ray or an engine.
        cls.functions = production_helpers((ROOT / "miles/ray/rollout/train_data_conversion.py").read_text())

    def setUp(self):
        module = types.ModuleType("miles.ray.rollout.train_data_conversion")
        module.__dict__.update(self.functions)
        self.enterContext(patch.dict(sys.modules, {module.__name__: module}))

    def process(self, args, samples):
        return self.functions["_post_process_rewards"](
            args, samples, custom_reward_post_process_func=cap_penalty.post_process
        )

    def test_single_cap_in_32_tied_answers_stays_small_at_zero_and_full_credit(self):
        for score in (0, 7):
            with self.subTest(score=score):
                samples = [sample(i, score, capped=i == 31) for i in range(32)]
                raw, combined = self.process(arguments(), samples)
                self.assertEqual(raw, [score] * 32)
                self.assertAlmostEqual(combined[-1], -0.05 * 31 / 32)
                self.assertAlmostEqual(combined[0], 0.05 / 32)
                self.assertLess(max(abs(value) for value in combined), 0.05)
                self.assertAlmostEqual(sum(combined), 0, places=6)

    def test_homogeneous_cap_groups_preserve_existing_quality_advantages(self):
        for capped in (False, True):
            samples = [sample(i, score, capped=capped) for i, score in enumerate([0, 2, 4, 7])]
            expected = self.functions["_post_process_rewards"](arguments(), samples, None)
            self.assertEqual(self.process(arguments(), samples), expected)

    def test_recorded_status_controls_cost_even_at_the_same_token_length(self):
        samples = [sample(0, 7, length=90000), sample(1, 7, capped=True, length=90000)]
        raw, combined = self.process(arguments(), samples)
        self.assertEqual(raw, [7, 7])
        self.assertAlmostEqual(combined[0], 0.025)
        self.assertAlmostEqual(combined[1], -0.025)

    def test_independent_arithmetic_and_permutation_with_mixed_question_groups(self):
        rng = random.Random(20261130)
        samples = [
            sample(32 * group + i, rng.randrange(8), capped=rng.choice([True, False]), group=group)
            for group in range(4)
            for i in range(32)
        ]
        expected = {}
        for group in range(4):
            rows = [row for row in samples if row.group_index == group]
            scores = [row.reward["reward"] for row in rows]
            mean = sum(scores) / 32
            std = math.sqrt(sum((value - mean) ** 2 for value in scores) / 31)
            cap_fraction = sum(row.status == Sample.Status.TRUNCATED for row in rows) / 32
            for row, value in zip(rows, scores, strict=True):
                expected[row.index] = (value - mean) / (std + 1e-6) - 0.05 * (
                    int(row.status == Sample.Status.TRUNCATED) - cap_fraction
                )
        rng.shuffle(samples)
        args = arguments(rollout_batch_size=4, global_batch_size=128)
        before_args, before_rewards = vars(args).copy(), copy.deepcopy([row.reward for row in samples])
        raw, combined = self.process(args, samples)
        self.assertEqual(raw, [row.reward["reward"] for row in samples])
        for row, value in zip(samples, combined, strict=True):
            self.assertAlmostEqual(value, expected[row.index], places=6)
        self.assertEqual(vars(args), before_args)
        self.assertEqual([row.reward for row in samples], before_rewards)

    def test_invalid_finish_and_question_identity_fail_instead_of_becoming_rewards(self):
        for change in ("aborted", "wrong_finish", "missing_group", "wrong_question", "duplicate_rollout"):
            with self.subTest(change=change):
                rows = [sample(0, 0), sample(1, 7)]
                if change == "aborted":
                    rows[1].status = Sample.Status.ABORTED
                elif change == "wrong_finish":
                    rows[1].reward["generator_truncated"] = 1
                elif change == "missing_group":
                    rows[1].group_index = None
                elif change == "wrong_question":
                    rows[1].metadata["question_key"] = "different"
                else:
                    rows[0].rollout_id = rows[1].rollout_id = 42
                with self.assertRaises(ValueError):
                    self.process(arguments(), rows)

    def test_later_normalization_and_wrong_reward_contract_are_rejected(self):
        for overrides in (
            {"normalize_advantages": True},
            {"grpo_std_normalization": False},
            {"rewards_normalization": False},
            {"advantage_estimator": "ppo"},
            {"reward_key": "other"},
            {"custom_rollout_log_function_path": None},
            {"custom_reward_post_process_path": None},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.process(arguments(**overrides), [sample(0, 0), sample(1, 7)])
        for score in (True, -1, 8, float("nan"), float("inf")):
            with self.subTest(score=score), self.assertRaises(ValueError):
                self.process(arguments(), [sample(0, 0), sample(1, score)])

    def test_empty_batch_is_finite_and_empty(self):
        self.assertEqual(self.process(arguments(), []), ([], []))

    def test_logging_exports_components_without_changing_raw_grades(self):
        # Use the actual step function. Only the tracking transport is replaced.
        source = ast.parse((ROOT / "miles/utils/metric_utils.py").read_text())
        node = next(
            node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "compute_rollout_step"
        )
        metrics_module = types.ModuleType("miles.utils.metric_utils")
        exec(compile(ast.Module(body=[node], type_ignores=[]), "metric_utils.py", "exec"), metrics_module.__dict__)
        tracking_module = types.ModuleType("miles.utils.tracking_utils")
        tracking_module.tracking = Mock()
        rows = [sample(0, 7), sample(1, 7, capped=True)]
        before = copy.deepcopy([row.reward for row in rows])
        with tempfile.TemporaryDirectory() as name, patch.dict(
            sys.modules,
            {
                metrics_module.__name__: metrics_module,
                tracking_module.__name__: tracking_module,
            },
        ):
            folder = Path(name) / "rollout_data"
            folder.mkdir()
            args = arguments(save_debug_rollout_data=str(folder / "rollout-{rollout_id}.pt"))
            self.assertFalse(cap_penalty.log_rollout(7, args, rows, {}, 1))
            with gzip.open(folder / "rollout-7.jsonl.gz", "rt") as stream:
                exported = [json.loads(line) for line in stream]
            _, delivered = self.process(args, rows)
        point = tracking_module.tracking.log.call_args.args[1]
        self.assertEqual(point["rollout/step"], 7)
        self.assertEqual(point["rollout/cap_penalty/quality_normalized"], 1)
        self.assertEqual(point["rollout/cap_penalty/cap_fraction"], 0.5)
        self.assertAlmostEqual(point["rollout/cap_penalty/cap_advantage_abs_max"], 0.025)
        self.assertEqual([row.reward for row in rows], before)
        self.assertEqual([row["reward"] for row in exported], before)
        for row, expected in zip(exported, delivered, strict=True):
            self.assertTrue(row["metadata"]["preserved"])
            self.assertEqual(row["metadata"][cap_penalty.METADATA_KEY]["combined_advantage"], expected)


class CapPenaltyConfigurationTests(unittest.TestCase):
    def test_overlay_changes_only_two_hook_paths_and_preserves_optimizer(self):
        base = ROOT / "experiments/tcs_async_rl"
        config, training = load_configs(base / "rl_easy_medium_236_v2.json")
        old, conversion = resolved_args(config, training, work_dir=Path("/work"), run_dir=Path("/run"), run_id="test")
        original = copy.deepcopy(config)
        overlay = json.loads((base / "cap_penalty.overrides.json").read_text())
        config["overrides"].update(overlay)
        new, new_conversion = resolved_args(
            config, training, work_dir=Path("/work"), run_dir=Path("/run"), run_id="test"
        )
        self.assertEqual({key for key in new if new[key] != old.get(key)}, set(overlay))
        self.assertEqual(conversion, new_conversion)
        self.assertEqual(new["lr"], 1e-6)
        self.assertEqual(new["global_batch_size"], 128)
        self.assertEqual(new["n_samples_per_prompt"], 32)
        self.assertEqual(new["rollout_batch_size"], 4)
        self.assertEqual(config["scope"], original["scope"])
        for changes in (
            {"normalize_advantages": True},
            {"disable_grpo_std_normalization": True},
            {"disable_rewards_normalization": True},
            {"custom_rollout_log_function_path": "other"},
            {"custom_convert_samples_to_train_data_path": "other"},
            {"reward_key": "other"},
        ):
            bad = copy.deepcopy(config)
            bad["overrides"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                resolved_args(bad, training, work_dir=Path("/work"), run_dir=Path("/run"), run_id="test")

    def test_provenance_and_single_writer_keep_quality_and_cost_separate(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            resolved = {
                "args": {
                    "custom_reward_post_process_path": cap_penalty.POST_PROCESS_PATH,
                    "custom_rollout_log_function_path": cap_penalty.LOG_PATH,
                }
            }
            (root / "resolved-config.json").write_text(json.dumps(resolved))
            config = training_log_config(root, resolved)
            self.assertEqual(config["advantage_definition"], cap_penalty.settings())
            self.assertEqual(config["training"]["custom_reward_post_process_path"], cap_penalty.POST_PROCESS_PATH)
            events = root / "events"
            events.mkdir()
            (events / "actor_cell00000_rank00000.jsonl").write_text(
                json.dumps({"type": "metric", "rollout_id": 7, "metrics": {"train/pg_loss": 0.1}}) + "\n"
            )
            points = [
                {"rollout/episode_raw_reward": 7},
                {
                    "rollout/cap_penalty/quality_normalized": 1,
                    "rollout/cap_penalty/cap_cost_mean": 0.025,
                    "rollout/step": 7,
                },
            ]
            (events / "rollout_executor.jsonl").write_text(
                "".join(json.dumps({"type": "metric", "rollout_id": 7, "metrics": point}) + "\n" for point in points)
            )
            rows = read_native_metrics(root)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rollout/episode_raw_reward"], 7)
        self.assertEqual(rows[0][CURATED_METRICS["return/quality_normalized"]], 1)
        self.assertEqual(rows[0][CURATED_METRICS["return/cap_cost"]], 0.025)


if __name__ == "__main__":
    unittest.main()
