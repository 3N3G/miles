import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from experiments.tcs_async_rl.finalization_notify import deliver


class FinalizationNotifyTests(unittest.TestCase):
    def test_exact_owner_and_one_delivery_after_success_or_failure(self):
        for phase in ["finished", "finalizing"]:
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                (root / "submission.json").write_text(json.dumps({"job_id": "602200", "session_uuid": "owner"}))
                owner = {"job_id": "602200", "session_uuid": "owner", "thread_id": "other"}
                (root / "thread-notification-config.json").write_text(json.dumps(owner))
                (root / "handoff-state.json").write_text(json.dumps({"phase": phase}))
                invoke = Mock(return_value=subprocess.CompletedProcess([], 0, "queued", ""))
                with self.assertRaisesRegex(ValueError, "recorded owner"):
                    deliver(root, invoke=invoke)
                invoke.assert_not_called()
                owner["thread_id"] = "owner"
                (root / "thread-notification-config.json").write_text(json.dumps(owner))
                deliver(root, invoke=invoke)
                deliver(root, invoke=invoke)
                invoke.assert_called_once()
                argv = invoke.call_args.args[0]
                self.assertEqual(argv[:4], ["codex", "queue", "--thread", "owner"])
                self.assertIn("FINISHED" if phase == "finished" else "NEEDS_REVIEW", argv[5])
                self.assertIn("Do not submit any GPU job", argv[5])
                self.assertEqual(json.loads((root / "finalization-notify-receipt.json").read_text())["returncode"], 0)


if __name__ == "__main__":
    unittest.main()
