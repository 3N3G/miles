import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from experiments.tcs_async_rl.gcs_run_archive import AnswerArchive
from experiments.tcs_async_rl.reward_hook import _post_score
from experiments.tcs_async_rl.reward_hook import prepare_smoke_row, question_key, scoring_request, validate_reward
from experiments.tcs_async_rl.reward_service import Scorer, make_app


class RewardHookTests(unittest.TestCase):
    def test_large_thinking_stays_out_of_the_judge_transport(self):
        sample = SimpleNamespace(
            status=SimpleNamespace(value="completed"),
            response=" " * 4_671_119 + "</think>Exact final answer.<|im_end|>",
            metadata={"question_key": "question"},
        )
        request = scoring_request(sample)
        self.assertEqual(request["final_answer"], "Exact final answer.")
        self.assertNotIn("response", request)
        self.assertLess(len(json.dumps(request).encode()), 256)
        sample.status.value = "truncated"
        sample.response = " " * 4_671_119
        self.assertEqual(scoring_request(sample)["final_answer"], "")

    def test_only_a_recorded_model_stop_or_length_limit_allows_an_empty_final(self):
        sample = SimpleNamespace(
            status=SimpleNamespace(value="truncated"),
            response="Wait. Wait.",
            metadata={"question_key": "question"},
        )
        self.assertTrue(scoring_request(sample)["generator_truncated"])
        sample.status.value = "completed"
        sample.response += "<|im_end|>"
        self.assertEqual(scoring_request(sample)["final_answer"], "")
        self.assertFalse(scoring_request(sample)["generator_truncated"])
        self.assertTrue(scoring_request(sample)["generator_completed"])
        sample.status.value = "aborted"
        with self.assertRaisesRegex(ValueError, "token limit"):
            scoring_request(sample)
        sample.response = "</think>Transport failure with partial text."
        with self.assertRaisesRegex(ValueError, "inference failure"):
            scoring_request(sample)

    def test_actor_prompt_contains_no_solution_or_rubric(self):
        row = {
            "problem": "question",
            "answer": "solution",
            "rubric": "criterion",
            "cohort": "SODA_2023",
            "paper_id": "paper",
            "node_id": "node",
        }
        prepared = prepare_smoke_row(row)
        self.assertEqual(prepared["prompt"], "question")
        self.assertNotIn("rubric", prepared)
        self.assertEqual(prepared["metadata"]["question_key"], question_key(row))
        self.assertNotEqual(question_key(row), question_key({**row, "rubric": "changed"}))

    def test_invalid_judge_result_cannot_become_zero(self):
        for value in (None, True, "0", -1, 8, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                validate_reward({"reward": value, "judge_order_gap": 0})
        with self.assertRaises(ValueError):
            validate_reward({"reward": 1, "judge_order_gap": float("nan")})
        self.assertEqual(validate_reward({"reward": 0, "judge_order_gap": 1}), {"reward": 0.0, "judge_order_gap": 1.0})

    def test_single_reference_has_one_score_and_no_fabricated_order_gap(self):
        result = {"reward": 5, "scores": [5], "grading_method": "reference_guided", "judge_presentations": 1}
        self.assertEqual(validate_reward(result), {"reward": 5.0, "judge_presentations": 1.0})
        for change in (
            {"judge_order_gap": 0},
            {"scores": [5, 5]},
            {"scores": [6]},
            {"judge_presentations": True},
            {"grading_method": "unknown"},
        ):
            with self.assertRaises(ValueError):
                validate_reward({**result, **change})


class RewardServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_lost_reply_reuses_one_grade_and_both_archive_receipts(self):
        from aiohttp import ClientSession, web
        from aiohttp.test_utils import TestServer

        bodies, stages = [], []

        def publish(item, receipts):
            stages.append(item["stage"])
            return {"restore_verified": True, "receipt": item["id"]}

        async def handle(request):
            bodies.append(await request.read())
            result = await scorer.score(json.loads(bodies[-1]))
            if len(bodies) == 1:
                request.transport.abort()
            return web.json_response(result)

        with tempfile.TemporaryDirectory() as directory:
            scorer = self.scorer(directory)
            scorer.config = {"grading_method": "reference_guided"}
            scorer.archiver = AnswerArchive(Path(directory) / "archive", "test", publish=publish)
            body = json.dumps(dict(question_key=scorer.question_key, final_answer="proof", raw_generation={"index": 8})).encode()
            app = web.Application()
            app.router.add_post("/score", handle)
            with (
                patch("experiments.tcs_async_rl.reward_service.grade_one", return_value={"candidate": {"score": 3}}) as judge,
                patch("experiments.tcs_async_rl.reward_hook._TRANSPORT_DELAYS", (0,)),
                patch("experiments.tcs_async_rl.reward_hook.secrets.randbelow", return_value=0),
            ):
                async with TestServer(app) as server, ClientSession() as session:
                    result = await _post_score(session, server.make_url("/score"), body)
            self.assertEqual(result["reward"], 3)
            self.assertEqual(bodies, [body, body])
            self.assertEqual(stages, ["raw", "graded"])
            judge.assert_awaited_once()

    async def test_transport_exhaustion_propagates_and_http_errors_stop_immediately(self):
        import aiohttp

        errors = [
            aiohttp.ClientOSError(104, "reset"),
            aiohttp.ClientConnectorError(None, ConnectionRefusedError()),
            aiohttp.ServerDisconnectedError(),
            aiohttp.ClientPayloadError(),
        ]
        session = Mock()
        session.post.side_effect = errors
        with patch("experiments.tcs_async_rl.reward_hook._TRANSPORT_DELAYS", (1, 2, 4)), patch("asyncio.sleep") as pause:
            with self.assertRaises(aiohttp.ClientPayloadError):
                await _post_score(session, "local", b"same")
        self.assertEqual(pause.await_count, 3)
        self.assertEqual(session.post.call_count, 4)
        for status in (422, 502, 503):
            session = Mock()
            response = AsyncMock()
            response.__aenter__.return_value.status = status
            session.post.return_value = response
            with self.assertRaisesRegex(RuntimeError, f"HTTP {status}"):
                await _post_score(session, "local", b"same")
            session.post.assert_called_once()

    def scorer(self, directory):
        # Avoid credentials and paid calls. Exercise the live scoring path with a fake judge.
        scorer = Scorer.__new__(Scorer)
        scorer.question_key = "approved-question"
        scorer.row = {"problem": "question"}
        scorer.judge = scorer.config = {}
        scorer.prompt = "judge"
        scorer.key = "unused-test-placeholder"
        scorer.budget = None
        scorer.directory = Path(directory)
        scorer.semaphore = asyncio.Semaphore(4)
        scorer.in_flight = {}
        scorer.archiver = None
        return scorer

    async def test_reference_guided_cap_is_actually_judged_once(self):
        with tempfile.TemporaryDirectory() as directory:
            scorer = self.scorer(directory)
            scorer.config = {"grading_method": "reference_guided"}
            scorer.judge = {"reasoning_effort": "high"}

            async def grade(**kwargs):
                self.assertEqual(kwargs["candidate"], "")
                self.assertFalse(kwargs["swapped"])
                self.assertEqual(kwargs["judge"]["reasoning_effort"], "high")
                return {"candidate": {"score": 0}, "reference": None}

            with patch("experiments.tcs_async_rl.reward_service.grade_one", side_effect=grade) as mocked:
                result = await scorer.score(
                    {"question_key": scorer.question_key, "final_answer": "", "generator_truncated": True}
                )
            self.assertEqual(mocked.call_count, 1)
            self.assertEqual(result["scores"], [0])
            self.assertNotIn("judge_order_gap", result)
            self.assertEqual(
                validate_reward(result), {"reward": 0.0, "judge_presentations": 1.0, "generator_truncated": 1.0}
            )

    async def test_normal_model_stop_without_a_final_is_actually_judged_and_transport_errors_still_raise(self):
        from aiohttp.test_utils import TestClient, TestServer

        with tempfile.TemporaryDirectory() as directory:
            scorer = self.scorer(directory)
            scorer.config = {"grading_method": "reference_guided"}
            scorer.judge = {"primary_model": "test", "reasoning_effort": "high"}
            sample = SimpleNamespace(status=SimpleNamespace(value="completed"),
                                     response="Wait. Wait.<|im_end|>", metadata={"question_key": scorer.question_key})
            with patch("experiments.tcs_async_rl.reward_service.grade_one", return_value={"candidate": {"score": 0}}) as grade:
                async with TestClient(TestServer(make_app(scorer))) as client:
                    response = await client.post("/score", json=scoring_request(sample))
                    self.assertEqual(response.status, 200)
                    result = validate_reward(await response.json())
            self.assertEqual(result, {"reward": 0.0, "judge_presentations": 1.0,
                                      "generator_truncated": 0.0, "generator_completed": 1.0})
            self.assertEqual(grade.call_args.kwargs["candidate"], "")
            scorer.in_flight.clear()
            with patch("experiments.tcs_async_rl.reward_service.grade_one", side_effect=RuntimeError("provider failure")):
                with self.assertRaisesRegex(RuntimeError, "provider failure"):
                    await scorer.score(scoring_request(sample))
            for change in ({"generator_completed": "yes"}, {"generator_truncated": True}):
                with self.assertRaises(ValueError):
                    await scorer.score({**scoring_request(sample), **change})

    async def test_final_only_transport_matches_legacy_grading_exactly(self):
        async def grade(**kwargs):
            self.assertEqual(kwargs["candidate"], "Exact final.")
            return {"candidate": {"score": 7}}

        with tempfile.TemporaryDirectory() as directory:
            scorer = self.scorer(directory)
            with patch("experiments.tcs_async_rl.reward_service.grade_one", side_effect=grade) as mocked:
                legacy = await scorer.score(
                    {"question_key": scorer.question_key, "response": "private thinking</think>Exact final."}
                )
                direct = await scorer.score({"question_key": scorer.question_key, "final_answer": "Exact final."})
            self.assertEqual(legacy, direct)
            self.assertEqual(mocked.call_count, 2)
            with self.assertRaises(ValueError):
                await scorer.score({"question_key": scorer.question_key, "response": "</think>x", "final_answer": "y"})

    async def test_http_empty_capped_answer_grades_without_transferring_large_thinking(self):
        from aiohttp.test_utils import TestClient, TestServer

        with tempfile.TemporaryDirectory() as directory:
            scorer = self.scorer(directory)
            sample = SimpleNamespace(
                response=" " * 4_671_119,
                status=SimpleNamespace(value="truncated"),
                metadata={"question_key": scorer.question_key},
            )
            scorer.judge = {"primary_model": "test", "reasoning_effort": "medium"}
            with patch("experiments.tcs_async_rl.reward_service.grade_one", return_value={"candidate": {"score": 0}}):
                async with TestClient(TestServer(make_app(scorer))) as client:
                    response = await client.post("/score", json=scoring_request(sample))
                    self.assertEqual(response.status, 200)
                    result = await response.json()
                    self.assertEqual(result["reward"], 0)
                    self.assertTrue(result["generator_truncated"])

    async def test_http_errors_keep_status_and_safe_diagnostics(self):
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer

        scorer = SimpleNamespace(score=AsyncMock(side_effect=web.HTTPRequestEntityTooLarge(max_size=2, actual_size=3)))
        with patch("builtins.print") as printed:
            async with TestClient(TestServer(make_app(scorer))) as client:
                response = await client.post("/score", json={})
                self.assertEqual(response.status, 413)
                self.assertEqual(await response.json(), {"error_type": "HTTPRequestEntityTooLarge"})
        logged = json.loads(printed.call_args.args[0])
        self.assertEqual(logged["event"], "score_error")
        self.assertEqual(logged["http_status"], 413)
        self.assertTrue(logged["frames"])

    async def test_order_average_and_concurrent_request_deduplication(self):
        async def grade(**kwargs):
            await asyncio.sleep(0)
            return {"candidate": {"score": 3 if kwargs["swapped"] else 2}}

        with tempfile.TemporaryDirectory() as directory:
            scorer = self.scorer(directory)
            request = {"question_key": scorer.question_key, "response": "thinking</think>final answer"}
            with patch("experiments.tcs_async_rl.reward_service.grade_one", side_effect=grade) as mocked:
                first, duplicate = await asyncio.gather(scorer.score(request), scorer.score(request))
            self.assertEqual(first, duplicate)
            self.assertEqual(first["reward"], 2.5)
            self.assertEqual(first["judge_order_gap"], 1)
            self.assertEqual(mocked.call_count, 2)

    async def test_incomplete_and_wrong_question_never_call_judge(self):
        with tempfile.TemporaryDirectory() as directory:
            scorer = self.scorer(directory)
            with patch("experiments.tcs_async_rl.reward_service.grade_one", new_callable=AsyncMock) as mocked:
                for request in (
                    {"question_key": "other", "response": "</think>answer"},
                    {"question_key": scorer.question_key, "response": "unfinished thinking"},
                    [],
                ):
                    with self.assertRaises(ValueError):
                        await scorer.score(request)
                mocked.assert_not_called()

    async def test_failed_judge_is_retryable_and_never_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            scorer = self.scorer(directory)
            request = {"question_key": scorer.question_key, "response": "</think>answer"}
            with patch(
                "experiments.tcs_async_rl.reward_service.grade_one", side_effect=RuntimeError("judge unavailable")
            ):
                with self.assertRaises(RuntimeError):
                    await scorer.score(request)
            self.assertFalse(scorer.in_flight)

    async def test_model_length_limit_uses_the_real_empty_answer_judgments(self):
        async def grade(**kwargs):
            self.assertEqual(kwargs["candidate"], "")
            return {"candidate": {"score": 0}}

        with tempfile.TemporaryDirectory() as directory:
            scorer = self.scorer(directory)
            request = {
                "question_key": scorer.question_key,
                "response": "Wait. Wait.",
                "generator_truncated": True,
            }
            with patch("experiments.tcs_async_rl.reward_service.grade_one", side_effect=grade) as mocked:
                result = await scorer.score(request)
            self.assertEqual(mocked.call_count, 2)
            self.assertEqual(result["reward"], 0)
            self.assertTrue(result["generator_truncated"])
            scorer.in_flight.clear()
            with patch("experiments.tcs_async_rl.reward_service.grade_one", return_value={"candidate": {"score": 1}}):
                with self.assertRaisesRegex(ValueError, "Empty-final rubric control failed"):
                    await scorer.score(request)
            with patch(
                "experiments.tcs_async_rl.reward_service.grade_one", side_effect=RuntimeError("provider failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "provider failed"):
                    await scorer.score(request)


if __name__ == "__main__":
    unittest.main()
