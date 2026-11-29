import concurrent.futures
import gzip
import hashlib
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.tcs_async_rl.toy_finalize_inference import read_trace


class TraceReadbackTests(unittest.TestCase):
    def test_concurrent_audits_have_independent_verified_files(self):
        payload = gzip.compress(b'{"reward": 1}\n')
        entry = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        barrier = threading.Barrier(2)
        targets = []

        def transfer(argv, **kwargs):
            target = Path(argv[-1])
            targets.append(target)
            target.write_bytes(payload)
            barrier.wait(timeout=5)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "submission.json").write_text(json.dumps({"remote_run": "/original"}))
            with patch("experiments.tcs_async_rl.toy_finalize_inference.read_index",
                       return_value={"evaluations/baseline.jsonl.gz": entry}), \
                    patch("experiments.tcs_async_rl.toy_finalize_inference.subprocess.run", side_effect=transfer):
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                    results = list(executor.map(
                        lambda _: read_trace(directory, "evaluations/baseline.jsonl.gz"), range(2)))
        self.assertEqual(results, [[{"reward": 1}], [{"reward": 1}]])
        self.assertNotEqual(targets[0], targets[1])
        self.assertTrue(all(not path.exists() for path in targets))
