import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.tcs_async_rl.diagnose_rl import completed_judge_receipt, question_comparisons, trace_summary
from experiments.tcs_async_rl.live_review import build_review
from experiments.tcs_async_rl.native_metrics import (
    compare_wandb,
    diagnostic_rollout_metrics,
    judge_finalization_status,
    live_status_summary,
    publish_audit,
    read_native_metrics,
    sync_live_audit,
    sync_terminal_audit,
    training_log_config,
)
from experiments.tcs_async_rl.optimizer_probe import change_producer_state, read_optimizer_snapshot
from experiments.tcs_async_rl.run_setup import freeze_judge_setup, publish_run_setup
from experiments.tcs_async_rl.sampled_entropy import summarize as summarize_sampled_entropy


class DiagnosticTests(unittest.TestCase):
    def test_finalization_waits_for_attempt_receipts_and_quiet_retry_interval_without_releasing_cost(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "judging").mkdir()
            ledger = root / "judging/budget.jsonl"
            call_id = "online-answer-0-abcdef012345-0"
            ledger.write_text(json.dumps({"event": "reserved", "call_id": call_id, "usd_delta": 0.02}) + "\n")
            os.utime(ledger, (100, 100))
            with patch("experiments.tcs_async_rl.native_metrics.time.time", return_value=200):
                self.assertTrue(judge_finalization_status(root)["finalization_pending"])
                (root / "judging/online-answer-order0-abcdef012345-attempt0.json").write_text(
                    json.dumps(
                        {
                            "identity": "online-answer",
                            "swapped": False,
                            "request_sha256": "abcdef012345",
                            "attempt": 0,
                        }
                    )
                )
                self.assertFalse(judge_finalization_status(root)["finalization_pending"])
                # A completed transport failure has no measured usage. Keep its
                # reservation in cost even after its receipt permits shutdown.
                self.assertEqual(
                    live_status_summary(root, [], "COMPLETED")["monitor/shared_judge_spent_reserved_usd"],
                    0.02,
                )
                os.utime(ledger, (190, 190))
                self.assertTrue(judge_finalization_status(root)["finalization_pending"])

    def test_terminal_publisher_keeps_scorer_alive_until_judging_drains(self):
        native = [{"optimizer_step": 25, "rollout/episode_raw_reward": 3.0, "train/pg_loss": 0.1}]
        remote = Mock(state="running", url="https://wandb.example/run")
        remote.scan_history.return_value = [
            {"audit/optimizer_step": 25, "audit/rollout/episode_raw_reward": 3.0}
        ]
        sdk = Mock()
        sdk.Api.return_value.run.return_value = remote
        sdk.init.return_value.resumed = True
        sdk.init.return_value.summary = {}
        with tempfile.TemporaryDirectory() as name:
            root = Path(name) / "run"
            root.mkdir()
            (root / "resolved-config.json").write_text(
                json.dumps({"args": {"wandb_team": "team", "wandb_project": "project"}, "run_id": "id"})
            )
            with patch.dict("sys.modules", {"wandb": sdk}), patch(
                "experiments.tcs_async_rl.native_metrics.read_native_metrics", return_value=native
            ), patch("experiments.tcs_async_rl.native_metrics.judge_finalization_status") as drain:
                drain.return_value = {"finalization_pending": True}
                pending = sync_live_audit(root, root, "COMPLETED")
                self.assertTrue(pending["finalization_pending"])
                self.assertFalse(sdk.Settings.call_args.kwargs["x_update_finish_state"])
                self.assertEqual(pending["phase"], "waiting_for_judge_receipts")
                logged = sdk.init.return_value.log.call_count
                drain.return_value = {"finalization_pending": False}
                remote.state = "finished"
                complete = sync_live_audit(root, root, "COMPLETED")
                self.assertFalse(complete["finalization_pending"])
                self.assertTrue(sdk.Settings.call_args.kwargs["x_update_finish_state"])
                self.assertEqual(sdk.init.return_value.log.call_count, logged)

    def test_status_cards_distinguish_restored_updates_and_unsettled_reservations(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "approved-config.json").write_text(json.dumps({"resume": {"iteration": 108}}))
            (root / "checkpoint-retention.jsonl").write_text(json.dumps({"rollout_id": 109}) + "\n")
            (root / "judging").mkdir()
            entries = [
                {"event": "reserved", "call_id": "done", "usd_delta": 0.02},
                {"event": "settled", "call_id": "done", "usd_delta": -0.018},
                {"event": "reserved", "call_id": "pending", "usd_delta": 0.03},
            ]
            (root / "judging/budget.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in entries) + '{"partial'
            )
            result = live_status_summary(root, [{"optimizer_step": 109}], "RUNNING")
            self.assertEqual(result["monitor/saved_total_optimizer_updates"], 110)
            self.assertEqual(result["monitor/new_durable_updates"], 1)
            self.assertAlmostEqual(result["monitor/shared_judge_settled_usd"], 0.002)
            self.assertAlmostEqual(result["monitor/shared_judge_spent_reserved_usd"], 0.032)
            self.assertEqual(result["monitor/shared_judge_pending_calls"], 1)

    def test_difficulty_returns_and_constant_groups_do_not_confuse_question_mix_with_signal(self):
        cache = {
            "a": {
                "summary": {
                    "rollout_ids": [109],
                    "by_question": {
                        "easy": {"scores": [7, 7], "capped": 0},
                        "medium": {"scores": [0, 0], "capped": 1},
                    },
                    "prompt_groups": [{"varied_rewards": False}, {"varied_rewards": False}],
                }
            },
            "b": {
                "summary": {
                    "rollout_ids": [110],
                    "by_question": {"medium": {"scores": [0, 4], "capped": 0}},
                    "prompt_groups": [{"varied_rewards": True}],
                }
            },
        }
        result = diagnostic_rollout_metrics(cache, {"easy": "easy", "medium": "medium", "unseen": "medium"})
        self.assertEqual(result[109]["rollout/by_difficulty/easy/raw_reward"], 7)
        self.assertEqual(result[109]["rollout/by_difficulty/medium/raw_reward"], 0)
        self.assertEqual(result[109]["rollout/constant_reward_group_fraction"], 1)
        self.assertEqual(result[110]["rollout/by_difficulty/medium/raw_reward"], 2)
        self.assertEqual(result[110]["rollout/constant_reward_group_fraction"], 0)
        self.assertEqual(result[109]["rollout/corpus_coverage_fraction"], 2 / 3)

    def test_exact_prompt_is_frozen_and_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            prompt = "Grade the original rubric.\nUnicode: γ.\n"
            (root / "prompt.txt").write_text(prompt)
            config = {
                "prompt_file": "prompt.txt",
                "grading_method": "reference_guided",
                "api_key": "test-secret",
            }
            public = freeze_judge_setup(root, root / "judge.json", config)
            resolved = {
                "args": {"lr": 1e-6},
                "judge_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "judge": {"primary_model": "test-judge", "api_key": "test-secret"},
                "judge_runtime": public,
            }
            (root / "resolved-config.json").write_text(json.dumps(resolved))
            logged = training_log_config(root, resolved)
            self.assertEqual(logged["judge_system_prompt"], prompt)
            self.assertNotIn("test-secret", json.dumps(logged))
            template = json.loads((root / "judge-request-template.json").read_text())
            self.assertEqual(
                json.loads(template[1]["content"])["reference_solution"], "{{reference_solution}}"
            )
            (root / "judge-system-prompt.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "prompt hash"):
                training_log_config(root, resolved)

    def test_training_log_uses_actual_gcs_policy_and_only_public_fields(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            archive = {"backend": "gcs", "final_weights_before_results": True, "raw_before_grading": True}
            (root / "approved-config.json").write_text(
                json.dumps({"artifact_archive": {**archive, "private_field": "excluded"}})
            )
            resolved = {"args": {}}
            (root / "resolved-config.json").write_text(json.dumps(resolved))
            self.assertEqual(training_log_config(root, resolved)["artifact_policy"], archive)

    def test_setup_files_and_console_do_not_add_history_or_repeat_on_heartbeat(self):
        config = {
            "resolved_config_sha256": "resolved",
            "judge_prompt_sha256": "prompt",
            "judge_system_prompt": "Actual prompt\n",
            "training": {"global_batch_size": 128},
        }
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            run = Mock()
            with patch("builtins.print") as printed:
                publish_run_setup(run, root, config)
                publish_run_setup(run, root, config)
            printed.assert_called_once()
            run.log.assert_not_called()
            self.assertEqual(run.save.call_count, 2)
            saved = json.loads((root / "setup/training-hyperparameters.json").read_text())
            self.assertEqual(saved, config)
            with self.assertRaisesRegex(ValueError, "changed"):
                publish_run_setup(run, root, {**config, "judge_prompt_sha256": "other"})

    def test_training_config_logs_actual_values_without_authentication_fields(self):
        resolved = {
            "args": {
                "lr": 1e-6,
                "global_batch_size": 128,
                "n_samples_per_prompt": 32,
                "use_dynamic_batch_size": True,
                "max_tokens_per_gpu": 98304,
                "sglang_enable_deterministic_inference": True,
                "sglang_attention_backend": "triton",
                "wandb_key": "test-only-secret",
                "api_key": "test-only-secret",
                "rm_url": "https://example.invalid/private-query",
            }
        }
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "resolved-config.json").write_text(json.dumps(resolved))
            (root / "submission.json").write_text(json.dumps({"walltime_seconds":1800}))
            (root / "events").mkdir()
            (root / "events/inference_controller.jsonl").write_text(json.dumps({
                "type":"engine_env_report", "server_info":{
                    "attention_backend":"triton", "enable_deterministic_inference":True,
                    "enable_fp32_lm_head":False, "api_key":"test-only-secret"}})+'\n')
            result = training_log_config(root, resolved)
        self.assertEqual(result["training"]["lr"], 1e-6)
        self.assertEqual(result["training"]["global_batch_size"], 128)
        self.assertTrue(result["training"]["use_dynamic_batch_size"])
        self.assertTrue(result["training"]["sglang_enable_deterministic_inference"])
        self.assertEqual(result["inference_engine"]["attention_backend"],"triton")
        self.assertFalse(result["inference_engine"]["enable_fp32_lm_head"])
        self.assertEqual(result["run_limits"]["walltime_seconds"],1800)
        self.assertNotIn("test-only-secret", json.dumps(result))
        self.assertNotIn("private-query", json.dumps(result))

    def test_training_config_includes_validated_parser_defaults(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            resolved = {"args": {"lr": 1e-6}}
            (root / "resolved-config.json").write_text(json.dumps(resolved))
            (root / "validated-native-arguments.json").write_text(
                json.dumps(
                    {"validated": {"lr": 1e-6, "clip_grad": 1.0, "entropy_coef": 0, "api_key": "test-secret"}}
                )
            )
            result = training_log_config(root, resolved)
            self.assertEqual(result["training"]["clip_grad"], 1)
            self.assertEqual(result["training"]["entropy_coef"], 0)
            self.assertEqual(result["training_arguments_source"], "validated-native-arguments.json:validated")
            self.assertNotIn("test-secret", json.dumps(result))

    def test_audit_follows_only_recorded_unfinished_judge_budget_retries(self):
        for invalid in (None, "valid_regraded", "changed_payload", "missing_link", "unfinished_only"):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as name:
                folder = Path(name)
                (folder / "service-manifest.json").write_text(
                    json.dumps(
                        {
                            "judge": {
                                "max_completion_tokens": 8,
                                "primary_model": "test",
                                "reasoning_effort": "high",
                            },
                            "judge_config": {"length_retry_max_completion_tokens": 32},
                            "prompt_sha256": hashlib.sha256(b"fixed prompt").hexdigest(),
                        }
                    )
                )

                def receipt(tokens, finish, message="same scoring request", root=folder):
                    payload = {
                        "max_completion_tokens": tokens,
                        "model": "test",
                        "reasoning_effort": "high",
                        "messages": [
                            {"role": "system", "content": "fixed prompt"},
                            {"role": "user", "content": message},
                        ],
                    }
                    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
                    path = root / f"online-example-order1-{digest[:12]}.json"
                    value = {
                        "payload": payload,
                        "request_sha256": digest,
                        "identity": "online-example",
                        "swapped": True,
                        "http_status": 200,
                        "body": {"choices": [{"finish_reason": finish}]},
                    }
                    path.write_text(json.dumps(value))
                    return path, value

                first, _ = receipt(8, "stop" if invalid == "valid_regraded" else "length")
                if invalid != "unfinished_only":
                    _, final = receipt(
                        16,
                        "stop",
                        "changed request" if invalid == "changed_payload" else "same scoring request",
                    )
                if invalid != "missing_link":
                    (folder / "length-retries.jsonl").write_text(
                        json.dumps({"receipt": str(first), "from_tokens": 8, "to_tokens": 16}) + "\n"
                    )
                original = first.read_bytes()
                if invalid is None:
                    self.assertEqual(completed_judge_receipt(folder, "online-example", 1), final)
                    self.assertEqual(first.read_bytes(), original)
                else:
                    with self.assertRaises(ValueError):
                        completed_judge_receipt(folder, "online-example", 1)

    def test_producer_control_rejects_another_run_and_queues_on_the_owned_loop(self):
        event, loop = Mock(), Mock()
        fn = SimpleNamespace(_producer_resumed=event, _worker=Mock())
        fn._worker.get_loop.return_value = loop
        actor = SimpleNamespace(args=SimpleNamespace(wandb_run_id="owned"), generate_rollout=fn)
        with self.assertRaises(ValueError):
            change_producer_state(actor, "pause", "other")
        loop.call_soon_threadsafe.assert_not_called()
        change_producer_state(actor, "pause", "owned")
        loop.call_soon_threadsafe.assert_called_once_with(event.clear)
        event.clear.assert_not_called()
        loop.call_soon_threadsafe.reset_mock()
        change_producer_state(actor, "resume", "owned")
        loop.call_soon_threadsafe.assert_called_once_with(event.set)

    def test_optimizer_probe_reads_cached_scalars_without_gradient_calls_or_mutation(self):
        optimizer = SimpleNamespace(
            grad_norms_by_group={"mtp": 0.7},
            param_groups=[{"lr": 1e-6, "weight_decay": 0.1}],
            get_grad_norm=Mock(side_effect=AssertionError("No collectives in a read-only probe")),
        )
        actor = SimpleNamespace(
            optimizer=optimizer,
            opt_param_scheduler=SimpleNamespace(
                num_steps=800, lr_decay_steps=1280, lr_decay_style="constant"
            ),
            _rank=0,
            args=SimpleNamespace(
                wandb_run_id="id",
                use_checkpoint_opt_param_scheduler=True,
                single_checkpoint=True,
                save_interval=105,
            ),
            _active_model_tag="actor",
        )
        result = read_optimizer_snapshot(actor)
        self.assertEqual(result["separate_gradient_norms"], {"mtp": 0.7})
        self.assertEqual(result["scheduler_counter"], 800)
        self.assertTrue(result["single_checkpoint"])
        self.assertEqual(result["save_interval"], 105)
        optimizer.get_grad_norm.assert_not_called()
        self.assertEqual(optimizer.param_groups, [{"lr": 1e-6, "weight_decay": 0.1}])

    def test_detailed_review_flags_wrong_update_direction_and_compares_only_repeated_questions(self):
        native = [
            {"optimizer_step": 25, "train/lr-pg_0": 1e-6, "train/update_direction/surrogate_gain": -0.1},
            {"optimizer_step": 26, "train/lr-pg_0": 1e-6},
            {"optimizer_step": 27, "train/lr-pg_0": 1e-6},
        ]
        groups = [
            {
                "rollout_ids": [step],
                "by_question": {key: {"scores": [reward], "lengths": [100], "capped": 0}},
                "example_file": "raw.json",
                "decode_tokens_by_weight_version": {},
            }
            for step, key, reward in [(25, "a", 1), (26, "b", 6), (27, "a", 2)]
        ]
        result = build_review(native, groups, [])
        self.assertEqual(result["completed_updates"], 3)
        self.assertEqual(result["flags_to_inspect"]["negative_observed_surrogate_gain"], [25])
        self.assertEqual(result["within_continuation_matched_visits"]["mean_change"], 1)
        self.assertEqual(result["within_continuation_matched_visits"]["questions"], 1)

    def test_resuming_filters_metric_history_restored_from_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "events").mkdir()
            (root / "approved-config.json").write_text(json.dumps({"resume": {"iteration": 24}}))
            for source, metric in [
                ("actor_cell00000_rank00000.jsonl", "train/pg_loss"),
                ("rollout_executor.jsonl", "rollout/episode_raw_reward"),
            ]:
                events = [
                    {"type": "metric", "rollout_id": step, "metrics": {metric: 1.0}} for step in [0, 24, 25]
                ]
                (root / "events" / source).write_text("\n".join(json.dumps(e) for e in events))
            self.assertEqual([r["optimizer_step"] for r in read_native_metrics(root)], [25])

    def test_sampled_surprisal_keeps_answer_and_token_weighting_separate_and_matches_questions(self):
        rows = [
            dict(
                optimizer_step=step,
                question_key=question,
                paper_id=question,
                mean_sampled_log_probability=-surprisal,
                response_tokens=tokens,
                tokens_with_support_size_one=0,
                reward=1,
            )
            for step, question, surprisal, tokens in [
                (0, "a", 1, 1),
                (0, "a", 3, 3),
                (1, "b", 8, 1),
                (2, "a", 2.5, 1),
            ]
        ]
        result = summarize_sampled_entropy(rows)
        self.assertEqual(result["groups"][0]["answer_mean_sampled_surprisal_nats"], 2)
        self.assertEqual(result["groups"][0]["token_weighted_sampled_surprisal_nats"], 2.5)
        self.assertEqual(len(result["repeated_questions"]), 1)
        self.assertEqual(result["repeated_questions"][0]["change_nats"], 0.5)

    def test_live_reader_waits_for_weight_publication_and_handles_a_nonzero_resume_step(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "events").mkdir()
            actor = root / "events/actor_cell00000_rank00000.jsonl"
            rollout = root / "events/rollout_executor.jsonl"
            actor.write_text(
                json.dumps(
                    {"type": "metric", "rollout_id": 25, "metrics": {"train/step": 25, "train/pg_loss": 0.1}}
                )
                + "\n"
            )
            rollout.write_text(
                json.dumps(
                    {
                        "type": "metric",
                        "rollout_id": 25,
                        "metrics": {"rollout/step": 25, "rollout/episode_raw_reward": 3},
                    }
                )
                + "\n"
            )
            self.assertEqual(read_native_metrics(root, allow_pending=True, require_publication=True), [])
            with actor.open("a") as stream:
                stream.write(
                    json.dumps(
                        {"type": "metric", "rollout_id": 25, "metrics": {"perf/update_weights_time": 0.1}}
                    )
                    + "\n"
                )
                stream.write('{"incomplete":')
            # Actor timing can describe the previous transfer. A long save can
            # still delay the current transfer after all these metrics exist.
            self.assertEqual(read_native_metrics(root, allow_pending=True, require_publication=True), [])
            (root / "events/main.jsonl").write_text(
                json.dumps({"type": "inference_engine_weight_checksum", "rollout_id": 25}) + "\n"
            )
            rows = read_native_metrics(root, allow_pending=True, require_publication=True)
            self.assertEqual([row["optimizer_step"] for row in rows], [25])

    def test_live_publisher_keeps_running_then_closes_failed_and_does_not_resend_verified_steps(self):
        native = [{"optimizer_step": 25, "rollout/episode_raw_reward": 3.0, "train/pg_loss": 0.1}]
        remote = Mock(state="running", url="https://wandb.example/run")
        remote.scan_history.return_value = [
            {"audit/optimizer_step": 25, "audit/rollout/episode_raw_reward": 3.0}
        ]
        sdk = Mock()
        sdk.Api.return_value.run.return_value = remote
        sdk.init.return_value.resumed = True
        sdk.init.return_value.summary = {}
        with tempfile.TemporaryDirectory() as name:
            root = Path(name) / "run"
            root.mkdir()
            (root / "resolved-config.json").write_text(
                json.dumps({"args": {"wandb_team": "team", "wandb_project": "project"}, "run_id": "id"})
            )
            with patch.dict("sys.modules", {"wandb": sdk}), patch(
                "experiments.tcs_async_rl.native_metrics.read_native_metrics", return_value=native
            ):
                receipt = sync_live_audit(root, root, "RUNNING")
                self.assertEqual(receipt["verified_points"], 1)
                self.assertFalse(sdk.Settings.call_args.kwargs["x_update_finish_state"])
                self.assertEqual(sdk.init.call_args.kwargs["id"], "id-native")
                remote.scan_history.assert_called_with(
                    keys=["audit/optimizer_step", "audit/rollout/episode_raw_reward"], use_cache=False
                )
                sync_live_audit(root, root, "RUNNING")
                self.assertEqual(sdk.init.call_count, 1)
                logged = sdk.init.return_value.log.call_count
                sent = json.loads((root / "wandb-submitted-metrics.json").read_text())
                with patch(
                    "experiments.tcs_async_rl.native_metrics.time.time",
                    return_value=sent["last_heartbeat_unix"] + 121,
                ):
                    refreshed = sync_live_audit(root, root, "RUNNING")
                self.assertEqual(sdk.init.call_count, 2)
                self.assertEqual(sdk.init.return_value.log.call_count, logged)
                self.assertEqual(refreshed["verified_points"], 1)
                self.assertEqual(refreshed["wandb_state"], "running")
                self.assertFalse(sdk.Settings.call_args.kwargs["x_update_finish_state"])
                remote.state = "failed"
                sync_live_audit(root, root, "TIMEOUT")
                self.assertTrue(sdk.Settings.call_args.kwargs["x_update_finish_state"])
                sdk.init.return_value.finish.assert_called_with(exit_code=1)

    def test_live_publisher_does_not_resend_an_upload_when_history_indexing_exceeds_its_readback_window(self):
        native = [{"optimizer_step": 25, "rollout/episode_raw_reward": 3.0, "train/pg_loss": 0.1}]
        remote = Mock(state="running", url="https://wandb.example/run")
        sdk = Mock()
        sdk.Api.return_value.run.return_value = remote
        sdk.init.return_value.summary = {}
        with tempfile.TemporaryDirectory() as name:
            root = Path(name) / "run"
            root.mkdir()
            (root / "resolved-config.json").write_text(
                json.dumps({"args": {"wandb_team": "team", "wandb_project": "project"}, "run_id": "id"})
            )
            with patch.dict("sys.modules", {"wandb": sdk}), patch(
                "experiments.tcs_async_rl.native_metrics.read_native_metrics", return_value=native
            ), patch("experiments.tcs_async_rl.native_metrics.time.sleep"):
                remote.scan_history.return_value = []
                pending = sync_live_audit(root, root, "RUNNING")
                self.assertEqual(pending["phase"], "waiting_for_history_index")
                self.assertEqual(pending["verified_points"], 0)
                self.assertFalse((root / "wandb-live-metrics.json").exists())
                remote.scan_history.return_value = [
                    {"audit/optimizer_step": 25, "audit/rollout/episode_raw_reward": 6.0}
                ]
                with self.assertRaisesRegex(RuntimeError, "readback failed"):
                    sync_live_audit(root, root, "RUNNING")
                remote.scan_history.return_value = [
                    {"audit/optimizer_step": 25, "audit/rollout/episode_raw_reward": 3.0}
                ]
                receipt = sync_live_audit(root, root, "RUNNING")
                self.assertEqual(receipt["verified_points"], 1)
                self.assertEqual(sdk.init.call_count, 1)
                sdk.init.return_value.log.assert_called_once()
                sdk.init.return_value.resumed = True
                remote.scan_history.return_value = []
                sent = json.loads((root / "wandb-submitted-metrics.json").read_text())
                with patch(
                    "experiments.tcs_async_rl.native_metrics.time.time",
                    return_value=sent["last_heartbeat_unix"] + 121,
                ), self.assertRaisesRegex(RuntimeError, "0/1 steps"):
                    sync_live_audit(root, root, "RUNNING")
                remote.state = "failed"
                remote.scan_history.return_value = []
                sdk.init.return_value.resumed = True
                with self.assertRaisesRegex(RuntimeError, "0/1 steps"):
                    sync_live_audit(root, root, "TIMEOUT")
                self.assertEqual(sdk.init.return_value.log.call_count, 1)

    def test_native_events_recover_reward_axis_after_offline_writer_collision(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "events").mkdir()
            actor, rollout = [], []
            for step, reward in enumerate([1.0, 6.0]):
                actor.extend(
                    [
                        {
                            "type": "metric",
                            "rollout_id": step,
                            "metrics": {"train/step": step, "train/pg_loss": 0.1},
                        },
                        {
                            "type": "metric",
                            "rollout_id": step,
                            "metrics": {"rollout/step": step, "rollout/raw_reward": reward},
                        },
                    ]
                )
                rollout.append(
                    {
                        "type": "metric",
                        "rollout_id": step,
                        "metrics": {"rollout/step": step, "rollout/episode_raw_reward": reward},
                    }
                )
            (root / "events/actor_cell00000_rank00000.jsonl").write_text("\n".join(map(json.dumps, actor)))
            path = root / "events/rollout_executor.jsonl"
            path.write_text("\n".join(map(json.dumps, rollout)))
            native = read_native_metrics(root)
            # A colliding W&B writer supplied the second reward with step zero.
            history = [
                {"rollout/step": 0, "rollout/episode_raw_reward": 1.0},
                {"rollout/step": 0, "rollout/episode_raw_reward": 6.0},
            ]
            audit = compare_wandb(
                native, history, metric="rollout/episode_raw_reward", step_key="rollout/step"
            )
            self.assertEqual(audit["missing_or_misassigned_native_steps"], [1])
            self.assertEqual(native[1]["rollout/episode_raw_reward"], 6.0)
            rollout[1]["metrics"]["rollout/step"] = 0
            path.write_text("\n".join(map(json.dumps, rollout)))
            with self.assertRaisesRegex(ValueError, "axis disagrees"):
                read_native_metrics(root)

    def test_question_matching_does_not_confuse_a_harder_second_pass_with_regression(self):
        def group(step, key, reward):
            return {
                "optimizer_step": step,
                "question_key": key,
                "paper_id": key,
                "mean_reward": reward,
                "cap_rate": 0,
                "mean_tokens": 100,
            }

        groups = [group(0, "easy", 7), group(1, "hard", 1), group(2, "hard", 2)]
        pairs = question_comparisons(groups)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["difference"], 1)
        self.assertEqual(pairs[0]["first_step"], 1)

    def test_trace_validation_rejects_selected_tokens_outside_the_replayed_support(self):
        sample = {
            "response_length": 2,
            "tokens": [99, 3, 4],
            "rollout_log_probs": [0.0, -0.5],
            "loss_mask": None,
            "rollout_sampling_mask": {"encoding": "csr", "ids": [3, 4, 5], "offsets": [0, 1, 3]},
            "weight_versions": [{"spans": [{"version": "0", "abs_start": 1, "abs_end": 3}]}],
            "status": "completed",
            "response": "thinking</think>answer",
            "final_answer": "answer",
        }
        result = trace_summary(sample)
        self.assertEqual(result["active_loss_tokens"], 2)
        self.assertEqual(result["tokens_with_support_size_one"], 1)
        sample["rollout_sampling_mask"]["ids"][1] = 8
        with self.assertRaises(AssertionError):
            trace_summary(sample)

    def test_full_support_audit_requires_logprobs_and_versions_without_fabricating_masks(self):
        sample = {
            "response_length": 2, "tokens": [99, 3, 4],
            "rollout_log_probs": [-0.1, -0.5], "loss_mask": [1, 1],
            "rollout_sampling_mask": None,
            "weight_versions": [{"spans": [{"version": "0", "abs_start": 1, "abs_end": 3}]}],
            "status": "completed", "response": "thinking</think>answer", "final_answer": "answer",
        }
        result = trace_summary(sample, sampling_support_replay=False)
        self.assertEqual(result["response_tokens"], 2)
        self.assertEqual(result["decode_tokens_by_version"], {0: 2})
        self.assertIsNone(result["support_ids"])
        self.assertIsNone(result["tokens_with_support_size_one"])
        with self.assertRaises(AssertionError):
            trace_summary(sample)
        for change in ({"rollout_log_probs": [-0.1]}, {"weight_versions": []}, {"rollout_sampling_mask": {"encoding": "csr"}}):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                trace_summary({**sample, **change}, sampling_support_replay=False)

    def test_surprisal_summary_preserves_unmeasured_restricted_support(self):
        row = {"optimizer_step": 0, "question_key": "q", "paper_id": "paper", "response_tokens": 2,
               "mean_sampled_log_probability": -0.2, "tokens_with_support_size_one": None, "reward": 1}
        result = summarize_sampled_entropy([row])
        self.assertIsNone(result["groups"][0]["singleton_support_token_fraction"])
        self.assertEqual(result["groups"][0]["token_weighted_sampled_surprisal_nats"], 0.2)

    def test_corrected_metrics_use_one_writer_and_a_separate_explicit_axis(self):
        run = Mock()
        publish_audit([{"optimizer_step": 3, "rollout/episode_raw_reward": 2.0}], run)
        run.define_metric.assert_any_call("audit/*", step_metric="audit/optimizer_step")
        run.log.assert_called_once_with({"audit/optimizer_step": 3, "audit/rollout/episode_raw_reward": 2.0})

    def test_toy_plot_sections_derive_from_the_same_optimizer_row(self):
        run = Mock()
        native = {'optimizer_step':7, 'rollout/episode_raw_reward':.2,
                  'train/full_policy_entropy':.5, 'rollout/countdown/solvable_solve_rate':.1}
        publish_audit([native], run, curated=True)
        point=run.log.call_args.args[0]
        self.assertEqual(point['audit/optimizer_step'],7)
        self.assertEqual(point['return/train'],point['audit/rollout/episode_raw_reward'])
        self.assertEqual(point['countdown/solve_rate'],.1)
        self.assertNotIn('policy/reference_kl',point)
        run.define_metric.assert_any_call('return/*',step_metric='audit/optimizer_step')

    def test_wandb_readback_retries_indexing_without_republishing_or_changing_terminal_state(self):
        native = [{"optimizer_step": 0, "rollout/episode_raw_reward": 2.0}]
        digest = hashlib.sha256(json.dumps(native, sort_keys=True).encode()).hexdigest()
        before = Mock(state="failed", summary={"audit/native_metrics_sha256": digest})
        delayed = Mock(state="failed")
        delayed.scan_history.return_value = [{"audit/optimizer_step": None}]
        indexed = Mock(state="failed", url="https://wandb.example/run")
        indexed.scan_history.return_value = [
            {"audit/optimizer_step": 0, "audit/rollout/episode_raw_reward": 2.0}
        ]
        sdk = Mock()
        sdk.Api.return_value.run.side_effect = [before, delayed, indexed]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "resolved-config.json").write_text(
                json.dumps({"args": {"wandb_team": "team", "wandb_project": "project"}, "run_id": "id"})
            )
            with patch.dict("sys.modules", {"wandb": sdk}), patch(
                "experiments.tcs_async_rl.native_metrics.read_native_metrics", return_value=native
            ), patch("experiments.tcs_async_rl.native_metrics.time.sleep") as sleep:
                receipt = sync_terminal_audit(root, root)
            sdk.init.assert_not_called()
            sleep.assert_called_once_with(2)
            self.assertEqual(receipt["verified_points"], 1)
            self.assertEqual(receipt["state_after"], "failed")


if __name__ == "__main__":
    unittest.main()
