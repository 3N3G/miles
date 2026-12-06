import copy
import json
import math
import subprocess
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.tcs_async_rl.backup_wake import deliver
from experiments.tcs_async_rl.medium_hard_filter import filter_group, group_decision


class MediumHardFilterTests(unittest.TestCase):
    def test_exact_zero_boundary_keeps_partial_credit(self):
        self.assertFalse(group_decision([0] * 8)[0])
        for scores in ([0] * 7 + [1], [1] * 8, [4] * 8, [0, 1, 2, 3, 4, 0, 1, 2]):
            with self.subTest(scores=scores):
                self.assertTrue(group_decision(scores)[0])

    def test_five_point_threshold_is_inclusive_and_requires_seven_answers(self):
        self.assertTrue(group_decision([5] * 6 + [4, 0])[0])
        self.assertFalse(group_decision([5] * 7 + [4])[0])
        self.assertFalse(group_decision([7] * 8)[0])

    def test_failures_invalid_grades_and_partial_groups_are_errors(self):
        for scores in ([0] * 7, [0] * 9, *([0] * 7 + [bad] for bad in (None, True, -1, 8, math.nan, math.inf))):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                group_decision(scores)

    def test_native_adapter_preserves_rewards_and_checks_group_ownership(self):
        @dataclass
        class FilterOutput:
            keep: bool
            reason: str | None = None

        module = types.ModuleType("miles.rollout.filter_hub.base_types")
        module.FilterOutput = FilterOutput
        args = SimpleNamespace(n_samples_per_prompt=8, reward_key="reward")
        rows = [SimpleNamespace(group_index=2, metadata={"question_key": "p"},
                                reward={"reward": value}, get_reward_value=lambda args, value=value: value)
                for value in [0, 1, 2, 3, 4, 5, 6, 7]]
        rewards = copy.deepcopy([row.reward for row in rows])
        with patch.dict(sys.modules, {module.__name__: module}):
            self.assertTrue(filter_group(args, rows).keep)
            self.assertEqual([row.reward for row in rows], rewards)
            rows[-1].metadata = {"question_key": "other"}
            with self.assertRaises(ValueError):
                filter_group(args, rows)

    def test_backup_notification_targets_only_owner_and_does_not_repeat(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            owner = directory / "owning-thread.json"
            invoke = Mock(return_value=subprocess.CompletedProcess([], 0, "queued", ""))
            owner.write_text(json.dumps({"session_uuid": "own", "thread_id": "other", "notification_enabled": True}))
            with self.assertRaises(ValueError):
                deliver(directory, "COMPLETED", invoke=invoke)
            invoke.assert_not_called()
            owner.write_text(json.dumps({"session_uuid": "own", "thread_id": "own", "notification_enabled": True}))
            deliver(directory, "COMPLETED", invoke=invoke)
            deliver(directory, "COMPLETED", invoke=invoke)
            invoke.assert_called_once()
            self.assertEqual(invoke.call_args.args[0][:4], ["codex", "queue", "--thread", "own"])


if __name__ == "__main__":
    unittest.main()
