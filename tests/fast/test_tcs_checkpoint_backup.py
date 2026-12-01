import hashlib
import tempfile
import unittest
from pathlib import Path

from experiments.tcs_async_rl.checkpoint_backup import manifest


class CheckpointBackupTests(unittest.TestCase):
    def test_backup_captures_hidden_metadata_tracker_and_rollout_state(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            files = {
                "latest_checkpointed_iteration.txt": b"24",
                "iter_0000024/.metadata": b"distributed layout",
                "iter_0000024/__0_0.distcp": b"optimizer and weights",
                "rollout/24/data_source.pt": b"source state",
            }
            for relative, data in files.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            (root / ".cache").mkdir()
            (root / ".cache/upload.lock").touch()
            iteration, entries = manifest(root)
            self.assertEqual(iteration, 24)
            self.assertEqual(set(entries), set(files))
            for path, data in files.items():
                self.assertEqual(entries[path], {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})

    def test_incomplete_checkpoint_and_symlinks_cannot_qualify_for_eviction(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "latest_checkpointed_iteration.txt").write_text("24")
            selected = root / "iter_0000024"
            selected.mkdir()
            (selected / "__0_0.distcp").write_bytes(b"state")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                manifest(root)
            (selected / ".metadata").write_bytes(b"layout")
            (selected / "external").symlink_to(root / "latest_checkpointed_iteration.txt")
            with self.assertRaisesRegex(ValueError, "symlinks"):
                manifest(root)


if __name__ == "__main__":
    unittest.main()
