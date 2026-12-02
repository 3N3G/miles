import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments.tcs_async_rl.checkpoint_backup import manifest
from experiments.tcs_async_rl.checkpoint_eviction import evict


class CheckpointBackupTests(unittest.TestCase):
    def test_verified_box_eviction_rejects_bad_evidence_before_any_deletion(self):
        for condition in ("success", "receipt_digest", "wrong_source", "partial_backup", "changed_bytes", "wrong_scope", "extra_directory"):
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as name:
                root = Path(name) / "checkpoints"
                target = root / "iter_0000124"
                target.mkdir(parents=True)
                files = {
                    "latest_checkpointed_iteration.txt": b"124",
                    "iter_0000124/.metadata": b"layout",
                    "iter_0000124/__0_0.distcp": b"weights and optimizer",
                    "iter_0000124/__1_0.distcp": b"second rank",
                    "iter_0000124/metadata.json": b"{}",
                    "rollout/124/state.pt": b"preserve rollout",
                }
                for relative, data in files.items():
                    path = root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                _, entries = manifest(root)
                rows = [{"Path": key, "Size": len(data), "Hashes": {"sha1": hashlib.sha1(data).hexdigest()}}
                        for key, data in files.items()]
                backup = {"source": str(root), "destination": "cmu-box:verified/checkpoints", "readback_verified": True,
                          "verified_files": len(files), "verified_bytes": sum(map(len, files.values())),
                          "files": {key: {"Size": len(data)} for key, data in files.items()},
                          "remote_file_hashes_and_ids": rows}
                approval = {"checkpoint_root": str(root), "iteration": 124, "session_uuid": "owner",
                            "delete_after_verified_backup": True, "user_quote": "Delete verified old checkpoint124 files",
                            "files": [key for key in files if key.startswith("iter_0000124/")]}
                if condition == "wrong_source":
                    backup["source"] += "/different"
                elif condition == "partial_backup":
                    rows.pop()
                elif condition == "changed_bytes":
                    rows[2]["Hashes"]["sha1"] = "0" * 40
                elif condition == "wrong_scope":
                    approval["files"].pop()
                elif condition == "extra_directory":
                    (target / ".cache").mkdir()
                receipt_path = Path(name) / "backup-receipt.json"
                receipt_path.write_text(json.dumps(backup))
                approval["backup_receipt_sha256"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
                if condition == "receipt_digest":
                    approval["backup_receipt_sha256"] = "0" * 64
                if condition == "success":
                    result = evict(approval, entries, Path(name) / "evidence", "owner", backup_receipt=receipt_path)
                    self.assertFalse(target.exists())
                    self.assertTrue(result["remote_weight_backup_exists"])
                    self.assertEqual(result["preserved_files"], 2)
                else:
                    with self.assertRaises(ValueError):
                        evict(approval, entries, Path(name) / "evidence", "owner", backup_receipt=receipt_path)
                    for relative, data in files.items():
                        self.assertEqual((root / relative).read_bytes(), data)
                self.assertEqual((root / "rollout/124/state.pt").read_bytes(), b"preserve rollout")
                self.assertEqual((root / "latest_checkpointed_iteration.txt").read_bytes(), b"124")

    def test_scoped_eviction_preserves_other_iterations_tracker_and_rollout_state(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name) / "checkpoints"
            selected = root / "iter_0000024"
            selected.mkdir(parents=True)
            (root / "latest_checkpointed_iteration.txt").write_text("24")
            (selected / ".metadata").write_bytes(b"layout")
            (selected / "__0_0.distcp").write_bytes(b"old state")
            other = root / "iter_0000025"
            other.mkdir()
            (other / "__0_0.distcp").write_bytes(b"keep")
            rollout = root / "rollout/24/data_source.pt"
            rollout.parent.mkdir(parents=True)
            rollout.write_bytes(b"keep source")
            _, entries = manifest(root)
            approval = {"checkpoint_root": str(root), "iteration": 24, "session_uuid": "owner", "delete_without_backup": True, "user_quote": "Delete only iteration24 without backup"}
            receipt = evict(approval, entries, Path(name) / "evidence", "owner")
            self.assertFalse(selected.exists())
            self.assertEqual((other / "__0_0.distcp").read_bytes(), b"keep")
            self.assertEqual(rollout.read_bytes(), b"keep source")
            self.assertEqual((root / "latest_checkpointed_iteration.txt").read_text(), "24")
            self.assertTrue(receipt["protected_files_verified"])
            self.assertFalse(receipt["remote_weight_backup_exists"])

    def test_changed_checkpoint_and_wrong_session_cannot_be_deleted(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name) / "checkpoints"
            selected = root / "iter_0000024"
            selected.mkdir(parents=True)
            (root / "latest_checkpointed_iteration.txt").write_text("24")
            (selected / ".metadata").write_bytes(b"layout")
            (selected / "__0_0.distcp").write_bytes(b"original")
            _, entries = manifest(root)
            approval = {"checkpoint_root": str(root), "iteration": 24, "session_uuid": "owner", "delete_without_backup": True, "user_quote": "Delete only iteration24 without backup"}
            with self.assertRaisesRegex(ValueError, "exception"):
                evict(approval, entries, Path(name) / "evidence", "different")
            (selected / "__0_0.distcp").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "changed"):
                evict(approval, entries, Path(name) / "evidence", "owner")
            self.assertEqual((selected / "__0_0.distcp").read_bytes(), b"modified")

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
