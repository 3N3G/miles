import ast
import asyncio
import hashlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from experiments.tcs_async_rl.checkpoint_screen import screen, verify_pretrained_publication, verify_publication
from experiments.tcs_async_rl.regrade_live_screen import fingerprint, validation_receipts
from experiments.tcs_async_rl.rl_inputs import is_heldout_screen, question_set_key, read_bundle
from experiments.tcs_async_rl.heldout_inputs import DATASET, REVISION, freeze_rows
from experiments.tcs_async_rl.heldout_controls import controls
from experiments.tcs_async_rl.heldout_submit import start_owned
from experiments.tcs_async_rl.rl_smoke import validate_judge_qualification
from experiments.tcs_async_rl.screen_inputs import select_questions
from experiments.tcs_async_rl.supervise_screen import close_helpers, screen_acceptance


class CheckpointScreenTests(unittest.TestCase):
    def test_background_monitor_receives_the_callers_executable_path_without_replacing_a_live_owner(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with patch("experiments.tcs_async_rl.heldout_submit.unit_pid", side_effect=[0, 123]), patch(
                "experiments.tcs_async_rl.heldout_submit.subprocess.run"
            ) as invoke, patch.dict("os.environ", {"PATH": "/home/ubuntu/dotfiles/bin:/home/ubuntu/.local/bin:/usr/bin"}):
                receipt = start_owned(root, "supervisor", "owned.monitor", [], job_id="123")
            argv = invoke.call_args.args[0]
            self.assertIn("--setenv=PATH=/home/ubuntu/dotfiles/bin:/home/ubuntu/.local/bin:/usr/bin", argv)
            with patch("experiments.tcs_async_rl.heldout_submit.unit_pid", return_value=123), patch(
                "experiments.tcs_async_rl.heldout_submit.subprocess.run"
            ) as invoke:
                self.assertEqual(start_owned(root, "supervisor", "owned.monitor", [], job_id="123"), receipt)
                invoke.assert_not_called()

    def test_reference_warning_preserves_partial_grade_but_negative_and_schema_failures_still_block(self):
        rows = [{"cohort": conf, "prompt_type": kind, "problem": f"{conf}-{kind}-{i}",
                 "answer": "reference", "rubric": "1. [7 pts] proof"}
                for conf in ("FOCS_2026", "STOC_2026")
                for kind in ("proof_writing", "proof_strategy") for i in range(2)]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root / "input.json"
            source.write_text(json.dumps({"questions": rows}))

            def response(request, **_):
                candidate = json.loads(request.data)["final_answer"]
                value = 4 if candidate == "reference" else 0
                result = {"reward": value, "scores": [value], "identity": "test",
                          "grading_method": "reference_guided", "judge_presentations": 1}
                return io.BytesIO(json.dumps(result).encode())

            with patch("experiments.tcs_async_rl.heldout_controls.urllib.request.urlopen", side_effect=response):
                with self.assertRaisesRegex(ValueError, "control failed"):
                    controls(input_file=source, directory=root, port=18521)
                result = controls(input_file=source, directory=root, port=18521, allow_reference_warnings=True)
                self.assertEqual(result["checks"], 24)
                self.assertEqual(result["failures"], 8)
                self.assertEqual(result["blocking_failures"], 0)
                self.assertTrue(all(warning["observed"] == 4 for warning in result["reference_warnings"]))
                observed = json.loads((root / "online-controls.json").read_text())
                self.assertTrue(all(value["reward"] == 4 for key, value in observed.items() if key.endswith("reference")))

            invalid = {"reward": 1, "scores": [1], "identity": "test",
                       "grading_method": "reference_guided", "judge_presentations": 1}
            with patch("experiments.tcs_async_rl.heldout_controls.urllib.request.urlopen",
                       side_effect=lambda *a, **k: io.BytesIO(json.dumps(invalid).encode())):
                with self.assertRaisesRegex(ValueError, "control failed"):
                    controls(input_file=source, directory=root, port=18521, allow_reference_warnings=True)
            invalid["judge_presentations"] = 2
            with patch("experiments.tcs_async_rl.heldout_controls.urllib.request.urlopen",
                       side_effect=lambda *a, **k: io.BytesIO(json.dumps(invalid).encode())):
                with self.assertRaisesRegex(ValueError, "presentation"):
                    controls(input_file=source, directory=root, port=18521, allow_reference_warnings=True)

    def test_heldout_contract_cannot_enter_training_or_restore_a_different_dataset(self):
        row = {"problem": "q", "answer": "a", "rubric": "1. [7 pts] proof",
               "difficulty": "hard", "cohort": "FOCS_2026"}
        training = {"data": {"revision": "training", "eligible_configs": ["SODA_2023"],
                             "held_out_configs": ["FOCS_2026", "STOC_2026"]}}
        contract = {"questions": 1, "difficulties": ["hard"],
                    "heldout_evaluation": {"repo_id": DATASET, "revision": REVISION}}
        config = {"dataset_contract": contract, "evaluation_only": True,
                  "execution": "checkpoint_screen", "scope": {"optimizer_updates": 0}}
        self.assertTrue(is_heldout_screen(config))
        for change in ({"evaluation_only": False}, {"execution": "train"},
                       {"scope": {"optimizer_updates": 1}}, {"scope": {"optimizer_updates": False}}):
            with self.assertRaises(ValueError):
                is_heldout_screen({**config, **change})
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "bundle.json"
            bundle = {"dataset_repo_id": DATASET, "dataset_revision": REVISION,
                      "questions": [row], "question_set_key": question_set_key([row])}
            def read(evaluation_only):
                path.write_text(json.dumps(bundle))
                return read_bundle(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   training=training, contract=contract, evaluation_only=evaluation_only)
            with self.assertRaises(ValueError):
                read(False)
            self.assertEqual(read(True)[0], [row])
            bundle["dataset_repo_id"] = "different/source"
            with self.assertRaises(ValueError):
                read(True)
            bundle["dataset_repo_id"] = DATASET
            bundle["dataset_revision"] = "different-revision"
            with self.assertRaises(ValueError):
                read(True)

    def test_full_heldout_freeze_excludes_screen_scores_and_rejects_overlap_and_context_overflow(self):
        rows = []
        for conf in ("FOCS_2026", "STOC_2026"):
            for kind in ("proof_writing", "proof_strategy"):
                for index in range(30):
                    key = f"{conf}-{kind}-{index}"
                    rows.append({"problem_id": key, "paper_id": key, "node_id": key, "problem": key,
                                 "answer": "reference", "rubric": "1. [7 pts] proof", "difficulty": "hard",
                                 "prompt_type": kind, "target_level": "", "title": key, "topic_tags": "",
                                 "conf": conf, "screen_mean": 0.1, "screen_scores": [0.1] * 8})
        tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **_: messages[0]["content"],
                                    encode=lambda text, **_: list(range(len(text))))
        frozen = freeze_rows(rows, tokenizer=tokenizer, training_rows=[])
        self.assertEqual(len(frozen["questions"]), 120)
        self.assertTrue(all("screen_scores" not in row and "screen_mean" not in row
                            for row in frozen["questions"]))
        with self.assertRaisesRegex(ValueError, "overlap"):
            freeze_rows(rows, tokenizer=tokenizer, training_rows=[rows[0]])
        with self.assertRaisesRegex(ValueError, "composition"):
            freeze_rows([{**rows[0], "conf": "SODA_2026"}, *rows[1:]], tokenizer=tokenizer, training_rows=[])
        tokenizer.encode = lambda *_, **__: range(8305)
        with self.assertRaisesRegex(ValueError, "output budget"):
            freeze_rows(rows, tokenizer=tokenizer, training_rows=[])

    def test_screen_acceptance_rejects_training_or_checkpoint_side_effects(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "training-finished.json").write_text("{}")
            (root / "checkpoint-inventory.json").write_text(json.dumps({"iterations": []}))
            evidence = {"valid_updates": []}
            with patch("experiments.tcs_async_rl.supervise_screen.summarize", return_value={"answers": 384, "optimizer_updates": 0}) as summary, patch(
                "experiments.tcs_async_rl.supervise_screen.run_training_evidence", return_value=evidence
            ):
                state = {"state": "COMPLETED", "exit_code": "0:0"}
                self.assertTrue(screen_acceptance(root, state, expected_answers=384)["runtime_acceptance_passed"])
                summary.reset_mock()
                evidence["valid_updates"] = [[0, 0, 0]]
                self.assertFalse(screen_acceptance(root, state, expected_answers=384)["runtime_acceptance_passed"])
                summary.assert_not_called()
                evidence["valid_updates"] = []
                (root / "checkpoint-inventory.json").write_text(json.dumps({"iterations": [{"name": "iter_0"}]}))
                self.assertFalse(screen_acceptance(root, state, expected_answers=384)["runtime_acceptance_passed"])
                summary.assert_not_called()

    def test_screen_closure_rejects_another_sessions_or_replaced_helper(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / "tunnel-controller-process.json"
            for session, pid in [("other", "123"), ("mine", "456")]:
                path.write_text(json.dumps({"session_uuid": session, "unit": "miles-owned.service", "pid": 123}))
                with patch("experiments.tcs_async_rl.supervise_screen.subprocess.check_output", return_value=pid), patch(
                    "experiments.tcs_async_rl.supervise_screen.subprocess.run"
                ) as stop, self.assertRaises(ValueError):
                    close_helpers(root, "mine")
                stop.assert_not_called()

    def test_fresh_screen_requires_the_resolved_hf_comparison_and_stops_on_failure(self):
        for equality_enabled in [False, True]:
            with self.subTest(equality_enabled=equality_enabled):
                args = SimpleNamespace(reset_rollout_state=True, group_rm=False, load="base", debug_rollout_only=False,
                                       start_rollout_id=None, check_weight_update_equal=equality_enabled)
                actor = Mock()
                executor = SimpleNamespace(eval=AsyncMock())

                async def models(*_, run_args=args, run_actor=actor):
                    run_args.start_rollout_id = 0
                    return run_actor, None

                check = AsyncMock(side_effect=ValueError("HF weights differ"))
                initial = types.ModuleType("miles.backends.training_utils.weight_update.initial_check")
                initial.check_initial_weight_update = check
                placement = types.ModuleType("miles.ray.placement_group")
                placement.create_rollout_components = AsyncMock(return_value=(Mock(), executor, None))
                placement.create_training_models = models
                placement.update_weights = AsyncMock()
                orchestration = types.ModuleType("miles.utils.orchestration_utils")
                orchestration.init_orchestration_script = Mock()
                modules = {m.__name__: m for m in (initial, placement, orchestration)}
                with patch.dict(sys.modules, modules), self.assertRaises(ValueError):
                    asyncio.run(screen(args, disposer=Mock()))
                actor.train.assert_not_called()
                executor.eval.assert_not_awaited()
                if equality_enabled:
                    check.assert_awaited_once()
                else:
                    check.assert_not_awaited()

    def test_fresh_model_publication_requires_one_matching_pre_update_broadcast(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "main.jsonl"
            event = {"type": "inference_engine_weight_checksum", "rollout_id": -1,
                     "engine_checksums": [{"w": 1}] * 3}
            path.write_text(json.dumps(event) + "\n")
            self.assertTrue(verify_pretrained_publication(path)["initial_hf_comparison_passed"])
            for events in [[], [event, event], [{**event, "rollout_id": 0}],
                           [{**event, "engine_checksums": [{"w": 1}, {"w": 2}, {"w": 1}]}],
                           [{**event, "engine_checksums": [{}, {}, {}]}]]:
                path.write_text("".join(json.dumps(row) + "\n" for row in events))
                with self.assertRaises(ValueError):
                    verify_pretrained_publication(path)

    def test_baseline_reuse_rejects_changed_or_unfinished_requests(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / "original-case-order0.json"
            payload = {"model": "judge", "messages": [{"content": "frozen input"}]}
            receipt = {
                "payload": payload,
                "request_sha256": fingerprint(payload),
                "http_status": 200,
                "swapped": False,
                "body": {"choices": [{"finish_reason": "stop"}]},
            }
            path.write_text(json.dumps(receipt))
            (root / "verdicts.json").write_text(
                json.dumps({"case-01": {"reference_v5": [{"receipt": str(path)}]}})
            )
            self.assertEqual(validation_receipts(root), {fingerprint(payload): path})
            receipt["payload"]["messages"][0]["content"] = "different input"
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "changed request"):
                validation_receipts(root)
            receipt["request_sha256"] = fingerprint(receipt["payload"])
            receipt["body"]["choices"][0]["finish_reason"] = "length"
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                validation_receipts(root)

    def test_failed_observed_gate_needs_exact_scoped_user_acceptance(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            values = {
                "runtime.json": {
                    "grading_method": "reference_guided",
                    "training_config": "training.json",
                    "prompt_file": "prompt.txt",
                },
                "training.json": {"judge": {"primary_model": "gpt-6-luna", "reasoning_effort": "high"}},
                "selection.json": {"selected_method": "reference_guided"},
                "comparison.json": {"reference_guided": {"passes_observed_gate": False}},
                "controls.json": {"failures": []},
            }
            for file, value in values.items():
                (root / file).write_text(json.dumps(value))
            (root / "prompt.txt").write_text("fixed prompt")

            def digest(file):
                return hashlib.sha256((root / file).read_bytes()).hexdigest()

            q = {
                key: {"file": key + ".json", "sha256": digest(key + ".json")}
                for key in ("selection", "comparison", "controls")
            }
            q.update(
                runtime_config_sha256=digest("runtime.json"),
                training_config_sha256=digest("training.json"),
                prompt_sha256=digest("prompt.txt"),
            )
            config = {
                "judge_config": "runtime.json",
                "training_config": "training.json",
                "scope": {"prompt_count": 236},
                "judge_qualification": q,
            }
            with self.assertRaises(ValueError):
                validate_judge_qualification(config, root)
            acceptance = {
                "decision": "approved_launch_with_observed_judge_limitations",
                "prompt_sha256": digest("prompt.txt"),
                "judge_model": "gpt-6-luna",
                "reasoning_effort": "high",
                "questions": 236,
                "user_statement": "Then launch I give you permission",
            }
            (root / "acceptance.json").write_text(json.dumps(acceptance))
            q["user_acceptance"] = {"file": "acceptance.json", "sha256": digest("acceptance.json")}
            self.assertEqual(validate_judge_qualification(config, root), root / "selection.json")
            config["scope"]["prompt_count"] = 20
            with self.assertRaisesRegex(ValueError, "scope"):
                validate_judge_qualification(config, root)
            config.update(evaluation_only=True, execution="checkpoint_screen",
                          scope={"prompt_count": 120, "optimizer_updates": 0},
                          dataset_contract={"heldout_evaluation": {"repo_id": DATASET, "revision": REVISION}})
            self.assertEqual(validate_judge_qualification(config, root), root / "selection.json")
            config["scope"]["optimizer_updates"] = 1
            with self.assertRaisesRegex(ValueError, "zero-update"):
                validate_judge_qualification(config, root)
            config["scope"]["optimizer_updates"] = 0
            config["scope"]["prompt_count"] = 236
            (root / "prompt.txt").write_text("changed prompt")
            with self.assertRaises(ValueError):
                validate_judge_qualification(config, root)

    def test_fresh_phase_does_not_read_old_queues_but_default_restore_still_requires_them(self):
        source = ast.parse(Path("miles/ray/rollout/rollout_executor.py").read_text())
        method = next(
            node
            for node in ast.walk(source)
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "load"
        )
        with tempfile.TemporaryDirectory() as name:
            old_directory = Path(name) / "old-rollout"
            locate = Mock(return_value=old_directory)
            namespace = {"logger": Mock(), "compute_rollout_checkpoint_dir": locate}
            exec(
                compile(
                    ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                    "actual-rollout-restore",
                    "exec",
                ),
                namespace,
            )
            actor = SimpleNamespace(args=SimpleNamespace(reset_rollout_state=True, load="protected-source"))
            asyncio.run(namespace["load"](actor, 108))
            locate.assert_not_called()
            actor.args.reset_rollout_state = False
            with self.assertRaises(AssertionError):
                asyncio.run(namespace["load"](actor, 108))
            locate.assert_called_once()

    def test_selection_is_seeded_and_uses_both_strata_and_distinct_papers(self):
        rows = [
            {"difficulty": level, "cohort": "SODA_2023", "paper_id": f"{level}-{index}", "node_id": index}
            for level in ("easy", "medium")
            for index in range(20)
        ]
        selected = select_questions(rows)
        self.assertEqual(selected, select_questions(rows))
        self.assertEqual([row["difficulty"] for row in selected], ["easy"] * 6 + ["medium"] * 6)
        self.assertEqual(len({row["paper_id"] for row in selected}), 12)
        self.assertNotEqual(selected, select_questions(rows, seed=1))

    def test_screen_bundle_requires_the_explicit_frozen_contract(self):
        row = {
            "problem": "q",
            "answer": "a",
            "rubric": "1. [7 pts] proof",
            "difficulty": "medium",
            "cohort": "SODA_2023",
        }
        training = {"data": {"revision": "revision", "eligible_configs": ["SODA_2023"]}}
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "bundle.json"
            path.write_text(
                json.dumps(
                    {
                        "questions": [row],
                        "dataset_revision": "revision",
                        "question_set_key": question_set_key([row]),
                    }
                )
            )
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                read_bundle(path, expected_sha256=digest, training=training)
            rows, _ = read_bundle(
                path,
                expected_sha256=digest,
                training=training,
                contract={"questions": 1, "difficulties": ["medium"]},
            )
            self.assertEqual(rows, [row])

    def test_screen_rejects_weights_that_differ_from_the_saved_publication(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source, current = root / "source.jsonl", root / "current.jsonl"
            restored = root / "restored.jsonl"
            restored.write_text("")
            event = {
                "type": "inference_engine_weight_checksum",
                "rollout_id": 108,
                "engine_checksums": [{"weight": 1}] * 3,
            }
            source.write_text(json.dumps(event) + "\n")
            current.write_text(json.dumps(event) + "\n")
            self.assertTrue(
                verify_publication(
                    source, current, rollout_id=108, restored_events=restored, expected_publications=1
                )["matches_source"]
            )
            event["engine_checksums"] = [{"weight": 2}] * 3
            current.write_text(json.dumps(event) + "\n")
            with self.assertRaisesRegex(ValueError, "differ"):
                verify_publication(
                    source, current, rollout_id=108, restored_events=restored, expected_publications=1
                )

    def test_resume_verifies_both_transfers_and_excludes_inherited_publications(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source, current, restored = (
                root / name for name in ("source.jsonl", "current.jsonl", "restored.jsonl")
            )
            event = {
                "type": "inference_engine_weight_checksum",
                "rollout_id": 108,
                "engine_checksums": [{"w": 1}] * 3,
            }
            inherited = {**event, "rollout_id": 107}
            prefix = json.dumps(inherited) + "\n"
            restored.write_text(prefix)
            source.write_text(prefix + json.dumps(event) + "\n")
            current.write_text(prefix + (json.dumps(event) + "\n") * 2)
            options = {"rollout_id": 108, "restored_events": restored, "expected_publications": 2}
            result = verify_publication(source, current, **options)
            self.assertEqual(result["new_publications_verified"], 2)
            for count in (1, 3):
                current.write_text(prefix + (json.dumps(event) + "\n") * count)
                with self.assertRaisesRegex(ValueError, "count"):
                    verify_publication(source, current, **options)
            current.write_text(
                prefix
                + json.dumps(event)
                + "\n"
                + json.dumps({**event, "engine_checksums": [{"w": 2}] * 3})
                + "\n"
            )
            with self.assertRaisesRegex(ValueError, "differ"):
                verify_publication(source, current, **options)
            current.write_text((json.dumps(event) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "history"):
                verify_publication(source, current, **options)


if __name__ == "__main__":
    unittest.main()
