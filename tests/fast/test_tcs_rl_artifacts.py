import gzip
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.tcs_async_rl.reward_hook import reward
from experiments.tcs_async_rl.rl_artifacts import portable_sample, save_generated_sample


class Array:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return list(self.values)


class Mask:
    def _as_tensors(self):
        return Array([2, 4, 3]), Array([0, 2, 3])


def sample_dict():
    return {
        "index": 7,
        "group_index": 1,
        "tokens": [1, 2, 3],
        "response": "thinking</think>answer",
        "response_length": 2,
        "status": "completed",
        "metadata": {"question_key": "question"},
        "rollout_log_probs": [-0.25, -0.5],
        "rollout_sampling_mask": Mask(),
    }


class ArtifactTests(unittest.TestCase):
    def test_replay_inputs_survive_portable_export_and_identical_raw_data_is_deduplicated(self):
        with tempfile.TemporaryDirectory() as directory:
            pattern = str(Path(directory) / "rollout-{rollout_id}.pt")
            first = save_generated_sample(pattern, sample_dict())
            second = save_generated_sample(pattern, sample_dict())
            self.assertEqual(first, second)
            saved = json.loads(first.read_text())
            self.assertEqual(saved["tokens"], [1, 2, 3])
            self.assertEqual(saved["rollout_log_probs"], [-0.25, -0.5])
            self.assertEqual(saved["rollout_sampling_mask"]["ids"], [2, 4, 3])
            self.assertEqual(saved["rollout_sampling_mask"]["offsets"], [0, 2, 3])
            self.assertEqual(saved["final_answer"], "answer")
            first.write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "Existing generated sample"):
                save_generated_sample(pattern, sample_dict())

    def test_recorded_empty_model_answer_links_to_its_actual_empty_judge_receipt(self):
        for status in ("completed", "truncated"):
            saved = portable_sample({**sample_dict(), "response": "Wait.<|im_end|>", "status": status})
            self.assertIsNone(saved["final_answer"])
            self.assertEqual(saved["judge_identity"], "online-e3b0c44298fc1c149afbf4c8")
        saved = portable_sample({**sample_dict(), "response": "Wait.", "status": "aborted"})
        self.assertIsNone(saved["judge_identity"])


class HookFailureEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_posted_raw_record_matches_the_saved_bytes_and_preserves_unicode(self):
        from aiohttp import web
        from aiohttp.test_utils import TestServer

        raw = {**sample_dict(), "response": 'Scratch</think>λ "a" \n </think>α\n"\\β"'}
        sample = SimpleNamespace(
            response=raw["response"],
            status=SimpleNamespace(value="completed"),
            metadata=raw["metadata"],
            to_dict=lambda: raw,
        )
        requests = []

        async def handle(request):
            self.assertEqual(request.content_type, "application/json")
            requests.append(await request.json())
            return web.json_response({"reward": 2, "judge_order_gap": 0})

        app = web.Application()
        app.router.add_post("/score", handle)
        async with TestServer(app) as server:
            for compression in ("gzip", "none", "disabled"):
                with self.subTest(compression=compression), tempfile.TemporaryDirectory() as root:
                    path = str(Path(root) / "rollout.pt") if compression != "disabled" else None
                    args = SimpleNamespace(rm_url=str(server.make_url("/score")), save_debug_rollout_data=path)
                    with patch.dict(os.environ, {"TCS_COMPRESS_ARTIFACTS": compression}):
                        result = await reward(args, sample)
                    self.assertEqual(result["reward"], 2)
                    payload = requests.pop()
                    self.assertEqual(payload["final_answer"], 'α\n"\\β"')
                    if path is None:
                        self.assertNotIn("raw_generation", payload)
                        continue
                    suffix = ".gz" if compression == "gzip" else ""
                    (saved,) = (Path(root) / "completed_samples").glob(f"*.generated.json{suffix}")
                    data = saved.read_bytes()
                    if compression == "gzip":
                        data = gzip.decompress(data)
                    self.assertEqual(hashlib.sha256(data.rstrip(b"\n")).hexdigest(), saved.name.split(".")[0])
                    self.assertEqual(json.loads(data), payload["raw_generation"])
                    self.assertEqual(payload["raw_generation"], portable_sample(raw))

    async def test_http_failure_preserves_model_output_and_does_not_create_a_zero_reward(self):
        class Response:
            status = 502

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class Session(Response):
            def __init__(self, **kwargs):
                pass

            def post(self, *args, **kwargs):
                return Response()

        fake_http = SimpleNamespace(ClientSession=Session, ClientTimeout=lambda **kwargs: None)
        sample = SimpleNamespace(
            response="thinking</think>answer",
            status=SimpleNamespace(value="completed"),
            metadata={"question_key": "question"},
            to_dict=sample_dict,
        )
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                rm_url="http://127.0.0.1:18491/score",
                save_debug_rollout_data=str(Path(directory) / "rollout-{rollout_id}.pt"),
            )
            with patch.dict(sys.modules, {"aiohttp": fake_http}):
                with self.assertRaisesRegex(RuntimeError, "HTTP 502"):
                    await reward(args, sample)
            files = list((Path(directory) / "completed_samples").glob("*.generated.json"))
            self.assertEqual(len(files), 1)
            self.assertEqual(json.loads(files[0].read_text())["tokens"], [1, 2, 3])
            outcomes = list(files[0].parent.glob("*.judge-*.json"))
            self.assertEqual(len(outcomes), 1)
            outcome = json.loads(outcomes[0].read_text())
            self.assertIsNone(outcome["result"])
            self.assertEqual(outcome["error_type"], "RuntimeError")


if __name__ == "__main__":
    unittest.main()
