"""Require raw publication before judging and matching graded IDs afterward."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from experiments.tcs_async_rl.gcs_run_archive import AnswerArchive, weights
from experiments.tcs_async_rl.reward_service import make_app
from experiments.tcs_async_rl.rl_archive import archive_chunks, archive_snapshot, upload_run
from experiments.tcs_async_rl.supervise import supervise
from tests.fast import test_tcs_reward_service as service_tests


def test_only_confirmed_absence_after_zero_updates_allows_failed_results(tmp_path):
    inventory = {"tracker": None, "iterations": []}
    result = {"runtime_acceptance_passed": False, "completed_updates": 0, "checkpoints": inventory}
    remote = tmp_path / "run"
    remote.mkdir()

    def inspect(state="FAILED", **changes):
        return weights(tmp_path, remote, scheduler_state=state, acceptance={**result, **changes})

    # Execute the actual remote inventory command on a temporary local tree.
    import subprocess

    run = subprocess.check_output
    with patch("experiments.tcs_async_rl.gcs_run_archive.subprocess.check_output",
               side_effect=lambda argv, **kw: run(["sh", "-c", argv[-1]], **kw)):
        with pytest.raises(ValueError, match="checkpoint"):
            inspect()
        (tmp_path / "checkpoint-inventory.json").write_text(json.dumps(inventory))
        assert inspect() is None
        assert not (tmp_path / "gcs-receipts/final-weights.verified.json").exists()
        for changes in ({"state": "COMPLETED"}, {"completed_updates": 1}, {"runtime_acceptance_passed": True},
                        {"checkpoints": {"tracker": "14", "iterations": []}}):
            with pytest.raises(ValueError, match="checkpoint"):
                inspect(**changes)
        output = remote / "checkpoints"
        output.mkdir()
        with pytest.raises(ValueError, match="checkpoint"):
            inspect()
        (output / "latest_checkpointed_iteration.txt").write_text("15")
        with pytest.raises(ValueError, match="checkpoint"):
            inspect()
        (output / "iter_0000015").mkdir()
        (output / "iter_0000015/.metadata").write_text("metadata")
        with patch("experiments.tcs_async_rl.gcs_run_archive.archive_one") as publish:
            assert inspect() is publish.return_value
            assert publish.call_args.args[0]["expected_files"] == {
                "latest_checkpointed_iteration.txt": 2, "iter_0000015/.metadata": 8
            }


def test_raw_precedes_judge_and_full_generation_survives(tmp_path):
    async def run():
        events, captured = [], []

        def publish(item, directory):
            value = json.loads((Path(item["source"]) / "example.json").read_text())
            events.append(item["stage"])
            captured.append(value)
            return {"receipt": "gs://fixture/" + item["stage"], "restore_verified": True}

        scorer = service_tests.RewardServiceTests().scorer(tmp_path)
        scorer.config = {"grading_method": "reference_guided"}
        scorer.archiver = AnswerArchive(tmp_path / "archive", "fixture", publish=publish)

        async def grade(**kwargs):
            assert events == ["raw"]
            assert kwargs["candidate"] == "proof"
            events.append("judge")
            return {"candidate": {"score": 3}, "reference": None}

        request = {"question_key": "approved-question", "final_answer": "proof", "generator_completed": True,
                   "raw_generation": {"response": "<think>private reasoning</think>proof", "index": 4}}
        with patch("experiments.tcs_async_rl.reward_service.grade_one", side_effect=grade):
            result = await scorer.score(request)
        assert events == ["raw", "judge", "graded"]
        assert result["reward"] == 3
        assert captured[0]["generation"]["response"] == request["raw_generation"]["response"]
        assert captured[0]["example_id"] == captured[1]["example_id"]
        assert captured[1]["raw_receipt"] == "gs://fixture/raw"

    asyncio.run(run())


def test_failed_raw_restore_prevents_judging_and_keeps_local_bytes(tmp_path):
    async def run():
        scorer = service_tests.RewardServiceTests().scorer(tmp_path)
        scorer.archiver = AnswerArchive(tmp_path / "archive", "fixture", publish=lambda *args: {
            "receipt": "gs://fixture/raw", "restore_verified": False})
        with patch("experiments.tcs_async_rl.reward_service.grade_one") as judge:
            with pytest.raises(ValueError, match="restore"):
                await scorer.score({"question_key": "approved-question", "final_answer": "proof",
                                    "generator_completed": True})
            judge.assert_not_called()
        assert list((tmp_path / "archive/raw").rglob("example.json"))

    asyncio.run(run())


def test_gcs_chunk_eviction_requires_restore(tmp_path):
    (tmp_path / "approved-config.json").write_text(json.dumps({"artifact_archive": {"backend": "gcs"}}))
    source = tmp_path / "rollout_data/rollout-0.jsonl.gz"
    source.parent.mkdir()
    source.write_bytes(b"closed trace fixture")
    with patch("experiments.tcs_async_rl.gcs_run_archive.archive_one", return_value={"restore_verified": False}):
        with pytest.raises(ValueError, match="restore"):
            archive_chunks(tmp_path)
    assert source.read_bytes() == b"closed trace fixture"
    with patch("experiments.tcs_async_rl.gcs_run_archive.archive_one", return_value={
            "restore_verified": True, "receipt": "gs://fixture/graded"}):
        archive_chunks(tmp_path)
    assert not source.exists()
    index = json.loads((tmp_path / "archive-index.json").read_text())
    assert index["rollout_data/rollout-0.jsonl.gz"]["gcs_receipt"] == "gs://fixture/graded"


def test_terminal_drain_waits_for_pending_grade_and_archive():
    async def run():
        from aiohttp.test_utils import TestClient, TestServer

        begun, release = asyncio.Event(), asyncio.Event()

        async def score(request):
            begun.set()
            await release.wait()
            return {"reward": 3}

        client = TestClient(TestServer(make_app(SimpleNamespace(score=score))))
        await client.start_server()
        try:
            pending = asyncio.create_task(client.post("/score", json={}))
            await begun.wait()
            drain = asyncio.create_task(client.post("/drain"))
            await asyncio.sleep(0.01)
            assert not drain.done()
            release.set()
            assert (await pending).status == 200
            response = await drain
            assert await response.json() == {"drained": True, "pending": 0}
            assert (await client.post("/score", json={})).status == 503
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("matching", [True, False])
def test_supervisor_adopts_only_the_exact_prestarted_scorer(tmp_path, matching):
    config = {"resource_stop": {}, "overrides": {"rm_url": "http://127.0.0.1:18531/score"}}
    config["resource_stop"] = {"walltime_margin_seconds": 3600}
    (tmp_path / "approved-config.json").write_text(json.dumps(config))
    (tmp_path / "submission.json").write_text(json.dumps({"job_id": "job", "session_uuid": "owner",
                                                         "source_commit": "commit"}))
    owned = {"snapshot": {}, "job_id": "job" if matching else "other", "session_uuid": "owner",
             "source_commit": "commit", "directory": str(tmp_path)}
    manifest = tmp_path / "prestarted.json"
    manifest.write_text(json.dumps(owned))
    cli = SimpleNamespace(directory=tmp_path, config=tmp_path / "config.json", session_uuid="owner",
                          prestarted_scorer=manifest, remote_directory=tmp_path, checkout=tmp_path, state_repo=tmp_path)
    service = Mock(pid=123, args=["experiments.tcs_async_rl.reward_service", str(tmp_path / "judging")])
    service.poll.return_value = None
    child = Mock(pid=456)
    child.poll.return_value = 0
    with patch("experiments.tcs_async_rl.supervise.load_configs", return_value=(config, {})), \
            patch("experiments.tcs_async_rl.supervise.AdoptedProcess", return_value=service), \
            patch("experiments.tcs_async_rl.supervise.start_service") as start, \
            patch("experiments.tcs_async_rl.supervise.subprocess.Popen", return_value=child), \
            patch("experiments.tcs_async_rl.supervise.watch") as watch:
        if matching:
            supervise(cli)
            assert watch.call_args.kwargs["children"][0] is service
        else:
            with pytest.raises(ValueError, match="Prestarted scorer"):
                supervise(cli)
            watch.assert_not_called()
        start.assert_not_called()


@pytest.mark.parametrize("publish", [upload_run, archive_snapshot])
def test_gcs_excludes_only_cli_help_from_both_result_paths(tmp_path, publish):
    (tmp_path / "approved-config.json").write_text(json.dumps({"artifact_archive": {"backend": "gcs"}}))
    (tmp_path / "training-help.log").write_text("generic argument list")
    (tmp_path / "training-arguments.log").write_text("actual arguments")
    with patch("experiments.tcs_async_rl.gcs_run_archive.snapshot") as snapshot:
        snapshot.return_value = {"receipt": "test", "restored_file_count": 2, "restored_file_bytes": 50}
        publish(tmp_path)
        assert set(snapshot.call_args.args[1]) == {"approved-config.json", "training-arguments.log"}
        assert snapshot.call_args.kwargs == {"stage": "results"}
    assert (tmp_path / "training-help.log").read_text() == "generic argument list"
