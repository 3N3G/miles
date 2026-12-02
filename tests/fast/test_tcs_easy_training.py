import asyncio
import copy
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.tcs_async_rl.grade_group import Budget, grade_one
from experiments.tcs_async_rl.hf_artifacts import verify_files
from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.reward_service import MultiScorer
from experiments.tcs_async_rl.rl_archive import (
    archive_chunks, archive_snapshot, artifact_entries, copy_trace_batch, invoke_upload, read_index,
)
from experiments.tcs_async_rl.rl_artifacts import file_sha256, retain_latest_checkpoint, save_generated_sample
from experiments.tcs_async_rl.rl_inputs import question_set_key, read_bundle
from experiments.tcs_async_rl.rl_smoke import native_argv
from experiments.tcs_async_rl.watch_rl import acceptance, consumed_rollouts, finish, run_training_evidence, watch

BASE = Path(__file__).resolve().parents[2] / "experiments/tcs_async_rl"


def question(index):
    return {
        "problem": f"question {index}",
        "answer": "reference",
        "rubric": "Total: 7 points\n1. [7 pt] correct proof",
        "difficulty": "easy",
        "cohort": "STOC_2023",
        "paper_id": f"paper{index}",
        "node_id": "node_0",
    }


class EasyDataTests(unittest.TestCase):
    def test_incomplete_job_event_does_not_append_to_registry(self):
        from experiments.tcs_async_rl.rl_job_state import record

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            registry = root / "experiments/tcs_async_rl/jobs.jsonl"
            registry.parent.mkdir(parents=True)
            with self.assertRaises(KeyError):
                record(root, {"job_id": "missing-status"}, summary="invalid event", next_action="unused")
            self.assertFalse(registry.exists())

    def test_output_sync_preserves_session_receipt_while_copying_native_evidence(self):
        from experiments.tcs_async_rl.watch_rl import sync_outputs

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source, destination = root / "remote", root / "vm"
            source.mkdir()
            destination.mkdir()
            owner = b'{"job_id":"999","session_uuid":"own"}\n'
            (destination / "submission.json").write_bytes(owner)
            (source / "submission.json").write_text('{"job_id":"999"}')
            (source / "rl-smoke.log").write_text("native optimizer evidence\n")
            run = subprocess.run

            def local_transport(argv, **kwargs):
                self.assertEqual(argv[-2], "amd:/remote/run/")
                return run([*argv[:-2], str(source) + "/", argv[-1]], **kwargs)

            with patch("experiments.tcs_async_rl.watch_rl.subprocess.run", side_effect=local_transport):
                sync_outputs(Path("/remote/run"), destination)
            self.assertEqual((destination / "submission.json").read_bytes(), owner)
            self.assertEqual((destination / "rl-smoke.log").read_bytes(), (source / "rl-smoke.log").read_bytes())

    def test_supervisor_owns_three_helpers_and_never_submits(self):
        from experiments.tcs_async_rl.amd_preflight import load_configs
        from experiments.tcs_async_rl.supervise import supervise

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            config = BASE / "rl_long_high_easy_v1.json"
            (root / "approved-config.json").write_text(json.dumps(load_configs(config)[0]))
            (root / "submission.json").write_text(json.dumps({"job_id": "999", "session_uuid": "own"}))
            cli = SimpleNamespace(
                directory=root,
                config=config,
                session_uuid="own",
                remote_directory=Path("/remote/run"),
                checkout=Path("/remote/code"),
                state_repo=root,
            )
            children = [Mock(pid=index, **{"poll.return_value": None}) for index in (1, 2, 3)]
            with patch("experiments.tcs_async_rl.supervise.start_service", return_value=(children[0], {})), patch(
                "experiments.tcs_async_rl.supervise.subprocess.Popen", side_effect=children[1:]
            ) as popen, patch("experiments.tcs_async_rl.supervise.watch") as watcher:
                supervise(cli)
            self.assertEqual(watcher.call_args.kwargs["children"], children)
            self.assertEqual(watcher.call_args.kwargs["job_id"], "999")
            self.assertEqual(
                [call.args[0][2] for call in popen.call_args_list],
                ["experiments.tcs_async_rl.reward_tunnel", "experiments.tcs_async_rl.resource_guard"],
            )
            for child in children:
                child.terminate.assert_called_once()
            cli.session_uuid = "different"
            with patch("experiments.tcs_async_rl.supervise.start_service") as service:
                with self.assertRaisesRegex(ValueError, "Only this session"):
                    supervise(cli)
                service.assert_not_called()

    def test_live_archive_rate_does_not_reduce_metric_or_terminal_checks(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            config = {
                "overrides": {"rm_url": "http://127.0.0.1:18500/score"},
                "incremental_archive": True,
                "archive_interval_seconds": 600,
                "wandb_metrics_source": "native_vm",
            }
            children = [Mock(), Mock()]
            for child in children:
                child.poll.return_value = None
            states = [{"state": "RUNNING"}] * 3 + [{"state": "COMPLETED"}]
            with patch("experiments.tcs_async_rl.watch_rl.load_configs", return_value=(config, {})), patch(
                "experiments.tcs_async_rl.watch_rl.remote_state", side_effect=states
            ), patch("experiments.tcs_async_rl.watch_rl.record"), patch(
                "experiments.tcs_async_rl.watch_rl.sync_outputs", return_value=0
            ) as sync, patch(
                "experiments.tcs_async_rl.watch_rl.consumed_rollouts"
            ), patch(
                "experiments.tcs_async_rl.watch_rl.archive_chunks"
            ) as archive, patch(
                "experiments.tcs_async_rl.watch_rl.sync_native_wandb"
            ) as metrics, patch(
                "experiments.tcs_async_rl.watch_rl.finish"
            ) as finish, patch(
                "experiments.tcs_async_rl.watch_rl.time.monotonic", side_effect=[0, 60, 600, 660]
            ), patch(
                "experiments.tcs_async_rl.watch_rl.time.sleep"
            ):
                watch(
                    job_id="123",
                    config_path=root / "config.json",
                    directory=root,
                    remote_directory=Path("/remote"),
                    checkout=Path("/checkout"),
                    state_repo=root,
                    children=children,
                )
            self.assertEqual(archive.call_count, 2)
            self.assertEqual(metrics.call_count, 3)
            self.assertEqual(sync.call_count, 4)
            self.assertEqual(finish.call_args.kwargs["scheduler"]["state"], "COMPLETED")

    def test_budget_timeout_does_not_mean_nonfinite_training(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "rl-smoke.log").write_text(
                "train op=train_step rollout=0 step=0 attempt=0 outcome=NORMAL valid_step=true\n"
                "step 0: {'train/pg_loss': 0.1, 'train/grad_norm': 0.18}\n"
            )
            (root / "checkpoint-inventory.json").write_text(
                json.dumps({"tracker": "0", "iterations": [{"files": 4, "bytes": 100}]})
            )
            with patch(
                "experiments.tcs_async_rl.watch_rl.consumed_rollouts",
                return_value=[{"samples": 32, "varied_rewards": True}],
            ):
                result = acceptance(
                    root, {"state": "TIMEOUT", "exit_code": "0:0"}, 40, minimum_varied_groups=1, retained_checkpoints=1
                )
            self.assertEqual(result["stop_reason"], "walltime_limit")
            self.assertEqual(result["completed_updates"], 1)
            self.assertTrue(result["checks"]["finite_step_metrics"])
            self.assertFalse(result["checks"]["optimizer_updates_recorded"])
            self.assertFalse(result["runtime_acceptance_passed"])

    def test_acceptance_checks_the_configured_batch_size(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with patch(
                "experiments.tcs_async_rl.watch_rl.consumed_rollouts",
                return_value=[{"samples": 128, "varied_rewards": True}],
            ):
                kwargs = dict(minimum_varied_groups=1, retained_checkpoints=1)
                old_shape = acceptance(root, {"state": "COMPLETED"}, 1, **kwargs)
                new_shape = acceptance(root, {"state": "COMPLETED"}, 1, expected_samples_per_update=128, **kwargs)
            self.assertFalse(old_shape["checks"]["consumed_groups_exported"])
            self.assertTrue(new_shape["checks"]["consumed_groups_exported"])

    def test_terminal_monitor_passes_the_resolved_global_batch_to_acceptance(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with patch("experiments.tcs_async_rl.auto_rl.remote"), patch(
                "experiments.tcs_async_rl.watch_rl.sync_outputs", return_value=0
            ), patch("experiments.tcs_async_rl.watch_rl.consumed_rollouts"), patch(
                "experiments.tcs_async_rl.watch_rl.archive_chunks"
            ), patch(
                "experiments.tcs_async_rl.watch_rl.acceptance", side_effect=RuntimeError("acceptance reached")
            ) as check:
                with self.assertRaisesRegex(RuntimeError, "acceptance reached"):
                    finish(
                        job_id="unused",
                        config_path=BASE / "rl_easy_overfit_v17.proposed.json",
                        directory=root,
                        remote_directory=Path("/remote"),
                        checkout=Path("/checkout"),
                        scheduler={"state": "COMPLETED"},
                        state_repo=root,
                    )
                self.assertEqual(check.call_args.kwargs["expected_samples_per_update"], 128)
                self.assertEqual(check.call_args.kwargs["initial_updates"], 99)

    def test_monitor_retries_terminal_archive_backpressure(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            config = {"overrides": {"rm_url": "http://127.0.0.1:18495/score"}}
            with patch("experiments.tcs_async_rl.watch_rl.load_configs", return_value=(config, {})), patch(
                "experiments.tcs_async_rl.watch_rl.remote_state", return_value={"state": "TIMEOUT"}
            ), patch("experiments.tcs_async_rl.watch_rl.record"), patch(
                "experiments.tcs_async_rl.watch_rl.sync_outputs", return_value=0
            ), patch(
                "experiments.tcs_async_rl.watch_rl.finish", side_effect=[RuntimeError("disk pressure"), None]
            ) as finish, patch(
                "experiments.tcs_async_rl.watch_rl.time.sleep"
            ):
                watch(
                    job_id="123",
                    config_path=root / "config.json",
                    directory=root,
                    remote_directory=Path("/remote"),
                    checkout=Path("/checkout"),
                    state_repo=root,
                    children=[Mock(), Mock()],
                )
            self.assertEqual(finish.call_count, 2)
            retry = json.loads((root / "archive-retry.json").read_text())
            self.assertEqual(retry["job_id"], "123")
            self.assertEqual(retry["scheduler"]["state"], "TIMEOUT")
            self.assertEqual(retry["phase"], "finalization_pending")

    def test_finalizer_recovers_after_monitor_error_without_finished_marker(self):
        from experiments.tcs_async_rl.finalize_rl_logs import finalize

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "submission.json").write_text('{"job_id":"123"}')
            (root / "approved-config.json").write_text("{}")
            original = '{"phase":"stopped","error_type":"RuntimeError"}\n'
            (root / "handoff-state.json").write_text(original)
            cli = SimpleNamespace(
                run_dir=root,
                job_id="123",
                config=root / "config.json",
                remote_run_dir=Path("/remote"),
                remote_checkout=Path("/checkout"),
                state_repo=root,
            )
            with patch("experiments.tcs_async_rl.finalize_rl_logs.load_configs", return_value=({}, {})), patch(
                "experiments.tcs_async_rl.finalize_rl_logs.controller_alive", return_value=False
            ), patch(
                "experiments.tcs_async_rl.finalize_rl_logs.remote_state", return_value={"state": "TIMEOUT"}
            ), patch(
                "experiments.tcs_async_rl.finalize_rl_logs.finish"
            ) as finish, patch(
                "experiments.tcs_async_rl.finalize_rl_logs.upload_run",
                return_value="https://huggingface.co/datasets/owner/data/commit/" + "a" * 40,
            ), patch(
                "experiments.tcs_async_rl.finalize_rl_logs.time.sleep", side_effect=AssertionError("Unexpected wait")
            ):
                finalize(cli)
            self.assertEqual(finish.call_args.kwargs["scheduler"]["state"], "TIMEOUT")
            self.assertEqual((root / "analysis-before-log-reader-repair/handoff-state.json").read_text(), original)
            self.assertTrue((root / "native-log-finalizer-complete.json").exists())

    def test_optimizer_metrics_are_read_from_the_native_subprocess_log(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "slurm-123.log").write_text("[rl-smoke] apptainer exec ...\n")
            (root / "rl-smoke.log").write_text(
                "train op=train_step rollout=0 step=0 attempt=0 outcome=NORMAL valid_step=true\n"
                "step 0: {'train/pg_loss': 0.1, 'train/grad_norm': 0.18}\n"
            )
            evidence = run_training_evidence(root)
            self.assertEqual(evidence["valid_updates"], [[0, 0, 0]])
            self.assertTrue(evidence["metrics"][0]["finite"])

    def test_weight_check_excludes_only_frozen_vision_tensors(self):
        config = json.loads((BASE / "rl_easy_overfit_v9.json").read_text())
        values = config["overrides"]
        self.assertTrue(values["check_weight_update_equal"])
        self.assertEqual(values["check_weight_update_skip_list"], ["visual."])
        self.assertEqual(
            native_argv({"check_weight_update_skip_list": values["check_weight_update_skip_list"]}),
            ["--check-weight-update-skip-list", "visual."],
        )

    def test_only_the_pinned_twenty_easy_eligible_questions_are_accepted(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / "bundle.json"
            rows = [question(i) for i in range(20)]
            training = json.loads((BASE / "config.sampling_repair_v2.json").read_text())
            bundle = {
                "questions": rows,
                "dataset_revision": training["data"]["revision"],
                "question_set_key": question_set_key(rows),
            }

            def check(value):
                path.write_text(json.dumps(value))
                return read_bundle(path, expected_sha256=file_sha256(path), training=training)

            self.assertEqual(len(check(bundle)[0]), 20)
            for field, value in [("cohort", "FOCS_2026"), ("difficulty", "hard")]:
                bad = copy.deepcopy(bundle)
                bad["questions"][0][field] = value
                with self.assertRaises(ValueError):
                    check(bad)
            bad = copy.deepcopy(bundle)
            bad["questions"][1] = bad["questions"][0]
            with self.assertRaises(ValueError):
                check(bad)


class MultiQuestionTests(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_http400_retries_exact_payload_and_preserves_failed_cache(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            config = json.loads((BASE / "judge_group_v2_inference_repair.json").read_text())
            config["grading_method"] = "reference_guided"
            verdict = {"candidate": [{"item": 1, "satisfied": True, "reason": "proved"}]}
            good = {
                "http_status": 200,
                "body": {
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(verdict)}}],
                },
            }
            kwargs = dict(
                identity="http400",
                candidate="answer",
                row=question(0),
                swapped=False,
                judge={"primary_model": "dummy", "reasoning_effort": "high", "max_completion_tokens": 8192},
                config=config,
                prompt="judge",
                key="dummy",
                budget=Budget(root, config),
                semaphore=asyncio.Semaphore(1),
                directory=root,
            )
            with patch("experiments.tcs_async_rl.grade_group.request_chat", side_effect=[{"http_status": 400}, good]) as client:
                result = await grade_one(**kwargs)
                failed = next(root.glob("*-attempt0.json"))
                failed_bytes = failed.read_bytes()
                await grade_one(**kwargs)
                next(root.glob("http400-order0-????????????.json")).unlink()
                await grade_one(**kwargs)
            self.assertEqual(result["candidate"]["score"], 7)
            self.assertEqual(client.call_count, 2)
            self.assertEqual(client.call_args_list[0].args[0], client.call_args_list[1].args[0])
            self.assertEqual(failed.read_bytes(), failed_bytes)
            self.assertEqual(len((root / "http-retries.jsonl").read_text().splitlines()), 1)

    async def test_known_http400_is_terminal_and_unknown_retries_are_bounded(self):
        for code in ("context_length_exceeded", None):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                config = json.loads((BASE / "judge_group_v2_inference_repair.json").read_text())
                config["grading_method"] = "reference_guided"
                response = {"http_status": 400, "provider_error": {"code": code}}
                with patch("experiments.tcs_async_rl.grade_group.request_chat", return_value=response) as client:
                    with self.assertRaises(RuntimeError):
                        await grade_one(
                            identity="bad400",
                            candidate="answer",
                            row=question(0),
                            swapped=False,
                            judge={"primary_model": "dummy", "reasoning_effort": "high", "max_completion_tokens": 8192},
                            config=config,
                            prompt="judge",
                            key="dummy",
                            budget=Budget(root, config),
                            semaphore=asyncio.Semaphore(1),
                            directory=root,
                        )
                self.assertEqual(client.call_count, 1 if code else config["max_attempts"])
                self.assertFalse(list(root.glob("bad400-order0-????????????.json")))

    async def test_malformed_verdict_retries_same_request_without_regrading_valid_score(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            config = json.loads((BASE / "judge_group_v2_inference_repair.json").read_text())
            config["grading_method"] = "reference_guided"
            verdict = {"candidate": [{"item": 1, "satisfied": True, "reason": "proved"}]}
            calls = []

            def receipt(payload, **kwargs):
                calls.append(payload)
                return {
                    "http_status": 200,
                    "body": {
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": json.dumps({"candidate": []} if len(calls) == 1 else verdict)},
                            }
                        ],
                    },
                }

            kwargs = dict(
                identity="malformed",
                candidate="answer",
                row=question(0),
                swapped=False,
                judge={"primary_model": "dummy", "reasoning_effort": "high", "max_completion_tokens": 8192},
                config=config,
                prompt="judge",
                key="dummy",
                budget=Budget(root, config),
                semaphore=asyncio.Semaphore(1),
                directory=root,
            )
            with patch("experiments.tcs_async_rl.grade_group.request_chat", side_effect=receipt):
                result = await grade_one(**kwargs)
                self.assertEqual(result["candidate"]["score"], 7)
                await grade_one(**kwargs)
                # A crash after the paid attempt but before canonical cache
                # publication must reuse the preserved attempt without billing.
                next(root.glob("malformed-order0-????????????.json")).unlink()
                await grade_one(**kwargs)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])
            self.assertEqual(len(list(root.glob("*-attempt*.json"))), 2)
            self.assertEqual(len((root / "malformed-verdict-retries.jsonl").read_text().splitlines()), 1)

    async def test_malformed_verdict_retries_are_bounded_and_never_return_zero(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            config = json.loads((BASE / "judge_group_v2_inference_repair.json").read_text())
            config["grading_method"] = "reference_guided"
            receipt = {
                "http_status": 200,
                "body": {
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"candidate":[]}'}}],
                },
            }
            with patch("experiments.tcs_async_rl.grade_group.request_chat", return_value=receipt) as client:
                with self.assertRaisesRegex(RuntimeError, "Malformed judge verdict retries exhausted"):
                    await grade_one(
                        identity="bad",
                        candidate="answer",
                        row=question(0),
                        swapped=False,
                        judge={"primary_model": "dummy", "reasoning_effort": "high", "max_completion_tokens": 8192},
                        config=config,
                        prompt="judge",
                        key="dummy",
                        budget=Budget(root, config),
                        semaphore=asyncio.Semaphore(1),
                        directory=root,
                    )
            self.assertEqual(client.call_count, 2 * config["max_attempts"])
            self.assertEqual(len(list(root.glob("*-attempt*.json"))), 2 * config["max_attempts"])
            self.assertFalse(list(root.glob("bad-order0-????????????.json")))

    async def test_failed_format_clarification_preserves_cache_and_verified_retry_provenance(self):
        from experiments.tcs_async_rl.diagnose_rl import completed_judge_receipt

        for expand_before_repair in (False, True):
            with self.subTest(expand_before_repair=expand_before_repair), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                config = json.loads((BASE / "judge_group_v2_inference_repair.json").read_text())
                config["grading_method"] = "reference_guided"
                judge = {"primary_model": "dummy", "reasoning_effort": "high", "max_completion_tokens": 8192}
                (root / "service-manifest.json").write_text(
                    json.dumps(
                        {
                            "judge_config": config,
                            "judge": judge,
                            "prompt_sha256": hashlib.sha256(b"judge").hexdigest(),
                        }
                    )
                )
                calls = []

                def receipt(payload, *, calls=calls, expand_before_repair=expand_before_repair, **kwargs):
                    calls.append(copy.deepcopy(payload))
                    repaired = "output_contract" in json.loads(payload["messages"][1]["content"])
                    capped = payload["max_completion_tokens"] == 8192 and (expand_before_repair or repaired)
                    content = (
                        {"candidate": [{"item": 1, "satisfied": True, "reason": "proved"}]}
                        if repaired
                        else {"candidate": []}
                    )
                    return {
                        "http_status": 200,
                        "body": {
                            "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                            "choices": [
                                {
                                    "finish_reason": "length" if capped else "stop",
                                    "message": {"content": json.dumps(content)},
                                }
                            ],
                        },
                    }

                kwargs = dict(
                    identity="format",
                    candidate="answer",
                    row=question(0),
                    swapped=False,
                    judge=judge,
                    config=config,
                    prompt="judge",
                    key="dummy",
                    budget=Budget(root, config),
                    semaphore=asyncio.Semaphore(1),
                    directory=root,
                )
                with patch("experiments.tcs_async_rl.grade_group.request_chat", side_effect=receipt), patch(
                    "experiments.tcs_async_rl.grade_group.asyncio.sleep"
                ):
                    result = await asyncio.wait_for(grade_one(**kwargs), timeout=5)
                    self.assertEqual(result["candidate"]["score"], 7)
                    budget_bytes = (root / "budget.jsonl").read_bytes()
                    await asyncio.wait_for(grade_one(**kwargs), timeout=5)
                    self.assertEqual((root / "budget.jsonl").read_bytes(), budget_bytes)
                self.assertEqual(len(calls), config["max_attempts"] + 2)
                self.assertEqual(len((root / "format-retries.jsonl").read_text().splitlines()), 1)
                final = completed_judge_receipt(root, "format", 0)
                self.assertEqual(final["payload"]["max_completion_tokens"], 16384)
                first = calls[0]
                self.assertEqual(
                    json.loads(first["messages"][1]["content"]),
                    {
                        "problem": question(0)["problem"],
                        "rubric": question(0)["rubric"],
                        "reference_solution": "reference",
                        "candidate_solution": "answer",
                    },
                )
                source = root / json.loads((root / "format-retries.jsonl").read_text())["invalid_attempt_receipts"][0]
                modified = json.loads(source.read_text())
                original = copy.deepcopy(modified)
                modified.pop("http_status")
                modified.pop("body")
                modified["error_type"] = "TimeoutError"
                source.write_text(json.dumps(modified))
                completed_judge_receipt(root, "format", 0)
                modified = original
                modified["body"]["choices"][0]["message"]["content"] = json.dumps(
                    {"candidate": [{"item": 1, "satisfied": True, "reason": "valid"}]}
                )
                source.write_text(json.dumps(modified))
                with self.assertRaisesRegex(ValueError, "valid judge verdict was rerolled"):
                    completed_judge_receipt(root, "format", 0)

    async def test_only_unfinished_judge_verdicts_get_bounded_token_retries(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            config = json.loads((BASE / "judge_group_v2_inference_repair.json").read_text())
            judge = {"primary_model": "dummy", "reasoning_effort": "medium", "max_completion_tokens": 8192}
            verdict = {key: [{"item": 1, "satisfied": True, "reason": "proved"}] for key in ("A", "B")}

            def receipt(payload, **kwargs):
                capped = payload["max_completion_tokens"] < 32768
                return {
                    "http_status": 200,
                    "body": {
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                        "choices": [
                            {
                                "finish_reason": "length" if capped else "stop",
                                "message": {"content": "" if capped else json.dumps(verdict)},
                            }
                        ],
                    },
                }

            kwargs = dict(
                identity="test",
                candidate="answer",
                row=question(0),
                swapped=False,
                judge=judge,
                config=config,
                prompt="judge",
                key="dummy",
                budget=Budget(root, config),
                semaphore=asyncio.Semaphore(1),
                directory=root,
            )
            with patch("experiments.tcs_async_rl.grade_group.request_chat", side_effect=receipt) as client:
                result = await grade_one(**kwargs)
                self.assertEqual(result["candidate"]["score"], 7)
                self.assertEqual(
                    [c.args[0]["max_completion_tokens"] for c in client.call_args_list], [8192, 16384, 32768]
                )
                await grade_one(**kwargs)
                self.assertEqual(client.call_count, 3)
            self.assertEqual(len(list(root.glob("*-attempt0.json"))), 3)
            self.assertEqual(len(list(root.glob("length-retries.jsonl"))), 1)

    async def test_question_routing_isolated_cache_and_shared_spending_cap(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            rows = [question(0), question(1)]
            path = root / "bundle.json"
            path.write_text(json.dumps({"questions": rows, "question_set_key": question_set_key(rows)}))
            with patch(
                "experiments.tcs_async_rl.reward_service.load_credentials", return_value={"OPENAI_API_KEY": "dummy"}
            ):
                service = MultiScorer(
                    input_file=path,
                    directory=root / "judging",
                    config_path=BASE / "judge_group_v1.json",
                    key_file=root / "unused",
                )
            first, second = service.scorers.values()
            self.assertIs(first.budget, second.budget)
            self.assertIs(first.semaphore, second.semaphore)

            async def grade(**kwargs):
                value = 0 if kwargs["row"]["problem"] == "question 0" else 7
                return {"candidate": {"score": value}, "reference": {"score": 7}}

            with patch("experiments.tcs_async_rl.reward_service.grade_one", side_effect=grade):
                results = await asyncio.gather(
                    *(
                        service.score({"question_key": question_key(row), "response": "thinking</think>same answer"})
                        for row in rows
                    )
                )
            self.assertEqual([r["reward"] for r in results], [0, 7])
            with self.assertRaises(ValueError):
                await service.score({"question_key": "foreign", "response": "answer"})


class ArchiveTests(unittest.TestCase):
    def test_frozen_snapshot_excludes_its_mutable_verifier_files_but_keeps_native_logs(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for relative in ('native.log','config.json','artifact-verification-request.json',
                             'artifact-verification.log','archive-publication.json','final-upload.log',
                             'archive-readbacks/old.json','checkpoints/state.pt','ray/output.log','.cache/file'):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('evidence')
            entries=artifact_entries(root)
            self.assertEqual(set(entries),{'native.log','config.json'})
            invoke=Mock(return_value=subprocess.CompletedProcess([],0,
                'https://huggingface.co/datasets/owner/data/commit/'+'a'*40,''))
            verify=Mock()
            result=archive_snapshot(root,invoke=invoke,verify=verify)
            self.assertEqual(result['verified_files'],2)
            self.assertEqual(verify.call_args.args[2],entries)
            self.assertEqual((root/'native.log').read_text(),'evidence')

    def test_failed_snapshot_verification_does_not_publish_a_success_receipt(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / 'native.log').write_text('evidence')
            invoke=Mock(return_value=subprocess.CompletedProcess([],0,
                'https://huggingface.co/datasets/owner/data/commit/'+'a'*40,''))
            with self.assertRaises(ValueError):
                archive_snapshot(root,invoke=invoke,verify=Mock(side_effect=ValueError('different')))
            self.assertFalse((root/'archive-publication.json').exists())
            self.assertTrue((root/'native.log').exists())

    def test_low_vm_space_blocks_submission_before_any_cluster_action(self):
        from experiments.tcs_async_rl.auto_rl import stage_and_submit

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with patch(
                "experiments.tcs_async_rl.rl_archive.shutil.disk_usage", return_value=SimpleNamespace(free=4 * 2**30)
            ), patch("experiments.tcs_async_rl.auto_rl.remote") as remote:
                with self.assertRaisesRegex(RuntimeError, "VM monitoring needs"):
                    stage_and_submit(
                        config_path=root / "missing.json",
                        source_commit="unused",
                        grades={},
                        directory=root,
                        work_dir=Path("/remote"),
                        checkout=Path("/checkout"),
                        remote_run=Path("/run"),
                    )
            remote.assert_not_called()

    def test_trace_transfer_stays_under_the_vm_batch_budget(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "rollout_data").mkdir()
            files = [
                ("rollout_data/rollout-0.jsonl.gz", 50 * 2**20),
                ("rollout_data/completed_samples/a.generated.json.gz", 50 * 2**20),
            ]
            answers = [
                subprocess.CompletedProcess([], 0, json.dumps(files), ""),
                subprocess.CompletedProcess([], 0, "", ""),
            ]
            with patch("experiments.tcs_async_rl.rl_archive.subprocess.run", side_effect=answers), patch(
                "experiments.tcs_async_rl.rl_archive.shutil.disk_usage", return_value=SimpleNamespace(free=2 * 2**30)
            ):
                remaining = copy_trace_batch(Path("/remote"), root)
            self.assertEqual(remaining, 1)
            self.assertEqual((root / "trace-transfer.list").read_text().strip(), "rollout_data/rollout-0.jsonl.gz")

    def test_low_space_defers_transfer_without_deleting_or_copying(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            result = subprocess.CompletedProcess(
                [], 0, json.dumps([("rollout_data/rollout-0.jsonl.gz", 20 * 2**20)]), ""
            )
            with patch("experiments.tcs_async_rl.rl_archive.subprocess.run", return_value=result) as invoke, patch(
                "experiments.tcs_async_rl.rl_archive.shutil.disk_usage", return_value=SimpleNamespace(free=512 * 2**20)
            ):
                with self.assertRaisesRegex(RuntimeError, "Trace transfer deferred"):
                    copy_trace_batch(Path("/remote"), root)
            self.assertEqual(invoke.call_count, 1)

    def test_evaluation_transcripts_are_bounded_and_evicted_only_after_verification(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/'evaluations').mkdir()
            path=root/'evaluations/baseline.jsonl.gz'
            path.write_bytes(b'portable evaluation')
            from experiments.tcs_async_rl.rl_archive import trace_paths
            self.assertEqual(trace_paths(root),[path])
            calls=[]
            def verify(directory,receipt,entries):
                self.assertTrue(path.exists())
                self.assertIn('evaluations/baseline.jsonl.gz',entries)
                calls.append('verified')
            with patch('experiments.tcs_async_rl.rl_archive.upload_run',return_value='immutable'):
                archive_chunks(root,verify=verify)
            self.assertEqual(calls,['verified'])
            self.assertFalse(path.exists())
            self.assertIn('evaluations/baseline.jsonl.gz',read_index(root))
            from experiments.tcs_async_rl.rl_archive import exclusion_file
            self.assertIn('/evaluations/baseline.jsonl.gz',exclusion_file(root).read_text())

    def test_one_oversized_trace_is_staged_alone_and_keeps_the_vm_reserve(self):
        for free, fits in [(2 * 2**30, True), (2**30 + 100 * 2**20, False)]:
            with tempfile.TemporaryDirectory() as name:
                root = Path(name)
                files = [("rollout_data/rollout-99.jsonl.gz", 150 * 2**20)]
                answers = [subprocess.CompletedProcess([], 0, json.dumps(files), "")]
                if fits:
                    answers.append(subprocess.CompletedProcess([], 0, "", ""))
                with patch("experiments.tcs_async_rl.rl_archive.subprocess.run", side_effect=answers) as invoke, patch(
                    "experiments.tcs_async_rl.rl_archive.shutil.disk_usage", return_value=SimpleNamespace(free=free)
                ):
                    if fits:
                        self.assertEqual(copy_trace_batch(Path("/remote"), root), 0)
                        self.assertEqual(invoke.call_count, 2)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "Trace transfer deferred"):
                            copy_trace_batch(Path("/remote"), root)
                        self.assertEqual(invoke.call_count, 1)

    def test_checkpoint_retention_never_leaves_this_runs_directory(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            save = root / "run/checkpoints"
            save.mkdir(parents=True)
            (save.parent / "submission.json").write_text('{"job_id":"123"}')
            old = save / "iter_0000004"
            current = save / "iter_0000009"
            old.mkdir()
            current.mkdir()
            (current / "state").write_text("keep")
            foreign = root / "foreign"
            foreign.mkdir()
            (foreign / "state").write_text("keep")
            (save / "iter_0000000").symlink_to(foreign, target_is_directory=True)
            retain_latest_checkpoint(SimpleNamespace(save=str(save)), 9, str(current), None)
            self.assertFalse(old.exists())
            self.assertTrue((current / "state").exists())
            self.assertTrue((foreign / "state").exists())
            with self.assertRaises(ValueError):
                retain_latest_checkpoint(SimpleNamespace(save=str(save)), 10, str(foreign), None)

    def make_trace(self, root):
        folder = root / "rollout_data"
        folder.mkdir()
        path = folder / "rollout-0.jsonl.gz"
        row = {
            "group_index": 0,
            "reward": {"reward": 5},
            "optimizer_rollout_id": 0,
            "weight_versions": [],
            "response_length": 2,
            "metadata": {"question_key": "q"},
            "status": "completed",
        }
        with gzip.open(path, "wt") as stream:
            stream.write(json.dumps(row) + "\n")
        (root / "rollout-export.json").write_text(
            json.dumps([{"path": str(path), "samples": 1, "sha256": file_sha256(path)}])
        )
        return path

    def test_different_constant_prompt_rewards_do_not_count_as_grpo_variation(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = self.make_trace(root)
            with gzip.open(path, "rt") as stream:
                template = json.loads(stream.readline())
            for varied in (False, True):
                with gzip.open(path, "wt") as stream:
                    for group in range(4):
                        for sample in range(32):
                            row = {
                                **template,
                                "group_index": group,
                                "metadata": {"question_key": f"q{group}"},
                                "reward": {"reward": group + int(varied and group == 0 and sample == 0)},
                            }
                            stream.write(json.dumps(row) + "\n")
                (root / "rollout-export.json").write_text(
                    json.dumps([{"path": str(path), "samples": 128, "sha256": file_sha256(path)}])
                )
                summary = consumed_rollouts(root)[0]
                self.assertEqual(summary["varied_rewards"], varied)
                self.assertEqual([g["samples"] for g in summary["prompt_groups"]], [32] * 4)
                self.assertEqual(sum(g["varied_rewards"] for g in summary["prompt_groups"]), int(varied))

    def test_verified_upload_can_evict_only_immutable_local_copies_and_reuse_summary(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = self.make_trace(root)
            before = consumed_rollouts(root)
            invoke = Mock(
                return_value=subprocess.CompletedProcess(
                    [], 0, "url=https://huggingface.co/datasets/owner/data/commit/" + "a" * 40, " "
                )
            )
            archive_chunks(root, invoke=invoke, verify=Mock())
            self.assertFalse(path.exists())
            self.assertTrue(read_index(root))
            self.assertEqual(before, consumed_rollouts(root))
            index = read_index(root)
            index["rollout_data/rollout-0.jsonl.gz"]["sha256"] = "wrong"
            (root / "archive-index.json").write_text(json.dumps(index))
            with self.assertRaises(ValueError):
                consumed_rollouts(root)

    def test_failed_or_ambiguous_upload_keeps_every_local_trace(self):
        for code, stdout in [(1, ""), (0, "no immutable receipt")]:
            with tempfile.TemporaryDirectory() as name:
                root = Path(name)
                path = self.make_trace(root)
                invoke = Mock(return_value=subprocess.CompletedProcess([], code, stdout, ""))
                with self.assertRaises((RuntimeError, subprocess.CalledProcessError)):
                    archive_chunks(root, invoke=invoke)
                self.assertTrue(path.exists())
                self.assertFalse(read_index(root))

    def test_failed_remote_hash_verification_keeps_the_local_trace(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = self.make_trace(root)
            invoke = Mock(
                return_value=subprocess.CompletedProcess(
                    [], 0, "https://huggingface.co/datasets/owner/data/commit/" + "a" * 40, ""
                )
            )
            with self.assertRaisesRegex(ValueError, "remote hash differs"):
                archive_chunks(root, invoke=invoke, verify=Mock(side_effect=ValueError("remote hash differs")))
            self.assertTrue(path.exists())
            self.assertFalse(read_index(root))

    def test_immutable_hub_lfs_and_git_hashes_are_checked_before_eviction(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = self.make_trace(root)
            relative = str(path.relative_to(root))
            entries = {relative: {"sha256": file_sha256(path), "bytes": path.stat().st_size}}
            remote = SimpleNamespace(
                path=f"miles/{root.name}/{relative}",
                size=path.stat().st_size,
                lfs=SimpleNamespace(sha256=file_sha256(path)),
                blob_id=None,
            )
            self.assertEqual(len(verify_files(root, entries, [remote])), 1)
            remote.path = "another-project/snapshot/" + relative
            self.assertEqual(len(verify_files(root, entries, [remote], prefix="another-project/snapshot/")), 1)
            with self.assertRaises(ValueError):
                verify_files(root, entries, [remote])
            remote.path = f"miles/{root.name}/{relative}"
            remote.lfs.sha256 = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA256 differs"):
                verify_files(root, entries, [remote])
            with self.assertRaisesRegex(ValueError, "missing"):
                verify_files(root, entries, [])
            remote.lfs = None
            remote.blob_id = hashlib.sha1(f"blob {path.stat().st_size}\0".encode() + path.read_bytes()).hexdigest()
            self.assertEqual(len(verify_files(root, entries, [remote])), 1)
            remote.blob_id = "0" * 40
            with self.assertRaisesRegex(ValueError, "Git blob differs"):
                verify_files(root, entries, [remote])

    @unittest.skipUnless(sys.platform == "linux", "Upload process groups require Linux")
    def test_upload_timeout_stops_client_descendants(self):
        code = (
            "import subprocess,sys,time; "
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']); "
            "print(p.pid,flush=True); time.sleep(60)"
        )
        with self.assertRaises(subprocess.TimeoutExpired) as raised:
            invoke_upload([sys.executable, "-c", code], capture_output=True, text=True, timeout=0.5, env=os.environ)
        pid = int(raised.exception.stdout.strip())
        path = Path(f"/proc/{pid}/stat")
        try:
            state = path.read_text().split(") ", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return
        self.assertIn(state, ("Z", "X"))

    def test_compressed_generated_output_roundtrips_exact_policy_replay_fields(self):
        with tempfile.TemporaryDirectory() as name:
            sample = {
                "response": "think</think>answer",
                "tokens": [1, 2, 3],
                "rollout_log_probs": [-0.1, -0.2],
                "status": "completed",
                "metadata": {"question_key": "q"},
                "response_length": 2,
            }
            path = save_generated_sample(str(Path(name) / "rollout-0.pt"), sample, compress=True)
            with gzip.open(path, "rt") as stream:
                row = json.load(stream)
            self.assertEqual(row["tokens"], sample["tokens"])
            self.assertEqual(row["rollout_log_probs"], sample["rollout_log_probs"])


if __name__ == "__main__":
    unittest.main()
