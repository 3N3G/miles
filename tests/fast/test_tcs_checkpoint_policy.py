import argparse
import ast
import asyncio
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from experiments.tcs_async_rl.amd_preflight import check_container_storage, load_configs
from experiments.tcs_async_rl.checkpoint_policy import check_storage, single_checkpoint, storage_required
from experiments.tcs_async_rl.rl_smoke import native_argv, resolved_args

from miles.utils.checkpoint_policy import should_save_checkpoint
from miles.utils.async_utils import eager_create_task


class RolloutFailureCheckpointTests(unittest.IsolatedAsyncioTestCase):
    def test_failure_save_validates_a_fresh_parser_namespace(self):
        tree = ast.parse(Path("miles/utils/arguments.py").read_text())
        validator = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "miles_validate_args")
        # Preserve the real validator's order. A fresh parser namespace has no
        # derived use_critic field until its authoritative assignment executes.
        statements = [n for n in validator.body if
                      (isinstance(n, ast.Assign) and any(ast.unparse(t) == "args.use_critic" for t in n.targets))
                      or (isinstance(n, ast.If) and ast.unparse(n.test) == "args.save_on_rollout_failure")]
        self.assertEqual(len(statements), 2)
        code = compile(ast.fix_missing_locations(ast.Module(body=statements, type_ignores=[])),
                       "failure-save-parser-order", "exec")
        for estimator in ("grpo", "ppo"):
            args = SimpleNamespace(save_on_rollout_failure=True, save="/work/output", fully_async=True,
                                   colocate=False, advantage_estimator=estimator)
            self.assertFalse(hasattr(args, "use_critic"))
            if estimator == "ppo":
                with self.assertRaisesRegex(AssertionError, "actor-only"):
                    exec(code, {"args": args})
            else:
                exec(code, {"args": args})
                self.assertFalse(args.use_critic)

    def test_opt_in_flag_defaults_off_and_rejects_unsupported_launches(self):
        tree = ast.parse(Path("miles/utils/arguments.py").read_text())
        call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.args
                    and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--save-on-rollout-failure")
        parser = argparse.ArgumentParser()
        exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.Expr(value=call)], type_ignores=[])),
                     "failure-save-flag", "exec"), {"parser": parser})
        self.assertFalse(parser.parse_args([]).save_on_rollout_failure)
        self.assertTrue(parser.parse_args(["--save-on-rollout-failure"]).save_on_rollout_failure)
        clause = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == "args.save_on_rollout_failure")
        code = compile(ast.fix_missing_locations(ast.Module(body=[clause], type_ignores=[])),
                       "failure-save-validation", "exec")
        valid = dict(save_on_rollout_failure=True, save="/work/output", fully_async=True,
                     colocate=False, use_critic=False)
        exec(code, {"args": SimpleNamespace(**valid)})
        for override in ({"save": None}, {"fully_async": False}, {"colocate": True}, {"use_critic": True}):
            with self.subTest(override=override), self.assertRaises(AssertionError):
                exec(code, {"args": SimpleNamespace(**(valid | override))})

    async def simulate(self, root, *, failure="rollout", enabled=True, failure_step=2):
        tree = ast.parse(Path("train_async.py").read_text())
        function = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "train")
        function.args.kwonlyargs[0].annotation = None
        events = []
        args = SimpleNamespace(
            colocate=False,
            fully_async=True,
            offload_rollout=False,
            offload_train=False,
            use_critic=False,
            eval_interval=None,
            start_rollout_id=0,
            num_rollout=10,
            update_weights_interval=1,
            save_trigger_sentinel=None,
            stop_after_save_trigger=False,
            save_interval=None,
            single_checkpoint=False,
            debug_exit_after_rollout=None,
            save=str(root),
            save_on_rollout_failure=enabled,
        )

        async def get(step):
            if step == failure_step:
                raise RuntimeError("reward request failed")
            return step

        async def train(step, data):
            events.append(("train", step))
            if failure == "optimizer" and step == 1:
                raise RuntimeError("optimizer partially failed")

        async def save_data(step):
            events.append(("data", step))
            if failure == "data_save":
                raise OSError("data save failed")
            (root / "rollout-state.json").write_text(json.dumps({"completed": step, "pending": [7]}))

        async def save_model(step, *, force_sync):
            events.append(("model", step, force_sync))
            (root / "model-state.json").write_text(json.dumps({"completed": step}))

        async def publish(*unused, rollout_id=None):
            events.append(("publish", rollout_id))

        actor = SimpleNamespace(train=train, save_model=save_model)
        executor = SimpleNamespace(get=get, save=save_data)
        controller = SimpleNamespace(prepare_rollout=AsyncMock())
        namespace = dict(
            asyncio=asyncio,
            os=os,
            partial=__import__("functools").partial,
            logger=Mock(),
            validate_async_off_policy_correction=Mock(),
            init_orchestration_script=Mock(),
            create_rollout_components=AsyncMock(return_value=(controller, executor, 20)),
            create_training_models=AsyncMock(return_value=(actor, None)),
            maybe_start_api_server=Mock(),
            maybe_start_mini_ft_controller=Mock(),
            update_weights=publish,
            check_initial_weight_update=AsyncMock(),
            EvalDispatcher=Mock(),
            eager_create_task=eager_create_task,
            remove_rollout_data_refs=Mock(),
            should_save_checkpoint=should_save_checkpoint,
            should_run_periodic_action=lambda *unused: False,
        )
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), "actual-async-driver", "exec"), namespace)
        expected = "optimizer partially failed" if failure == "optimizer" else "reward request failed"
        with self.assertRaisesRegex(RuntimeError, expected):
            await namespace["train"](args, disposer=Mock())
        return events

    async def test_rollout_error_saves_completed_state_before_reraising(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            events = await self.simulate(root)
            self.assertEqual([e for e in events if e[0] == "train"], [("train", 0), ("train", 1)])
            self.assertEqual(events[-2:], [("data", 1), ("model", 1, True)])
            self.assertEqual(json.loads((root / "model-state.json").read_text()), {"completed": 1})
            self.assertEqual(json.loads((root / "rollout-state.json").read_text()), {"completed": 1, "pending": [7]})

    async def test_never_saves_partial_optimizer_or_initial_failure_or_unrequested_state(self):
        for options in ({"failure": "optimizer"}, {"failure_step": 0}, {"enabled": False}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                events = await self.simulate(root, **options)
                self.assertFalse([e for e in events if e[0] in ("data", "model")])
                self.assertFalse(list(root.iterdir()))

    async def test_rollout_snapshot_failure_cannot_publish_model_or_hide_original_error(self):
        with tempfile.TemporaryDirectory() as name:
            events = await self.simulate(Path(name), failure="data_save")
            self.assertEqual(events[-1], ("data", 1))
            self.assertFalse([e for e in events if e[0] == "model"])


class CheckpointPolicyTests(unittest.TestCase):
    def test_requested_final_save_exits_after_publication_without_another_update(self):
        source = ast.parse(Path("train_async.py").read_text())
        function = next(
            node for node in source.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "train"
        )
        function = copy.deepcopy(function)
        # Optional distributed imports stay outside this test. Execute the
        # complete actual orchestration with stand-in workers and real files.
        function.args.kwonlyargs[0].annotation = None

        async def simulate(stop):
            with tempfile.TemporaryDirectory() as name:
                sentinel = Path(name) / "request"
                args = SimpleNamespace(
                    colocate=False,
                    fully_async=True,
                    offload_rollout=False,
                    offload_train=False,
                    use_critic=False,
                    eval_interval=None,
                    start_rollout_id=0,
                    num_rollout=10,
                    update_weights_interval=2,
                    save_trigger_sentinel=str(sentinel),
                    stop_after_save_trigger=stop,
                    save_interval=5,
                    single_checkpoint=False,
                    debug_exit_after_rollout=None,
                )
                events = []

                async def train(step, data):
                    events.append(("train", step))
                    if step == 2:
                        sentinel.touch()

                async def save_model(step, *, force_sync):
                    events.append(("save", step, force_sync))

                async def publish(*unused, rollout_id=None):
                    events.append(("publish", rollout_id))

                actor = SimpleNamespace(train=train, save_model=save_model)
                executor = SimpleNamespace(get=AsyncMock(return_value=None), save=AsyncMock())
                controller = SimpleNamespace(prepare_rollout=AsyncMock())
                namespace = dict(
                    asyncio=asyncio,
                    os=os,
                    partial=__import__("functools").partial,
                    logger=Mock(),
                    validate_async_off_policy_correction=Mock(),
                    init_orchestration_script=Mock(),
                    create_rollout_components=AsyncMock(return_value=(controller, executor, 20)),
                    create_training_models=AsyncMock(return_value=(actor, None)),
                    maybe_start_api_server=Mock(),
                    maybe_start_mini_ft_controller=Mock(),
                    update_weights=publish,
                    check_initial_weight_update=AsyncMock(),
                    EvalDispatcher=Mock(),
                    eager_create_task=AsyncMock(side_effect=lambda coro: asyncio.create_task(coro)),
                    remove_rollout_data_refs=Mock(),
                    should_save_checkpoint=should_save_checkpoint,
                    should_run_periodic_action=lambda step, interval, *other: interval is not None
                    and (step + 1) % interval == 0,
                )
                exec(
                    compile(
                        ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                        "actual-async-driver",
                        "exec",
                    ),
                    namespace,
                )
                await namespace["train"](args, disposer=Mock())
                return events

        events = asyncio.run(simulate(True))
        self.assertEqual([step for kind, step, *other in events if kind == "train"], [0, 1, 2])
        self.assertEqual(events[-2:], [("save", 2, True), ("publish", 2)])
        self.assertEqual(len([event for event in asyncio.run(simulate(False)) if event[0] == "train"]), 10)

    def test_cached_rl_image_uses_checkpoint_guard_without_relaxing_image_provisioning(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            sif = root / "image.sif"
            sandbox = root / "image.sandbox"
            sandbox.mkdir()
            q = {"mode": "rl_smoke", "container": {"minimum_free_bytes": 120 * 2**30}}
            with patch(
                "experiments.tcs_async_rl.amd_preflight.shutil.disk_usage",
                return_value=SimpleNamespace(free=90 * 2**30),
            ):
                with self.assertRaisesRegex(RuntimeError, "container preparation"):
                    check_container_storage(q, root, sif, sandbox)
                sif.touch()
                (sandbox / ".miles-ready").touch()
                self.assertTrue(check_container_storage(q, root, sif, sandbox)["cached_image"])
                q["mode"] = "group_check"
                with self.assertRaisesRegex(RuntimeError, "container preparation"):
                    check_container_storage(q, root, sif, sandbox)

    def test_native_flag_defaults_and_backend_validation(self):
        tree = ast.parse(Path("miles/utils/arguments.py").read_text())
        call = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--single-checkpoint"
        )
        parser = argparse.ArgumentParser()
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[ast.Expr(value=call)], type_ignores=[])),
                "native-flag",
                "exec",
            ),
            {"parser": parser},
        )
        self.assertFalse(parser.parse_args([]).single_checkpoint)
        self.assertTrue(parser.parse_args(["--single-checkpoint"]).single_checkpoint)
        clause = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.If) and ast.unparse(node.test) == "args.single_checkpoint"
        )
        code = compile(
            ast.fix_missing_locations(ast.Module(body=[clause], type_ignores=[])), "native-validation", "exec"
        )
        args = SimpleNamespace(
            single_checkpoint=True, train_backend="megatron", save="/work/run/checkpoints", save_interval=105
        )
        exec(code, {"args": args, "Path": Path})
        args.train_backend = "fsdp"
        with self.assertRaisesRegex(AssertionError, "Megatron only"):
            exec(code, {"args": args, "Path": Path})
        with tempfile.TemporaryDirectory() as name:
            args.train_backend = "megatron"
            args.save = name
            (Path(name) / "latest_checkpointed_iteration.txt").write_text("84")
            with self.assertRaisesRegex(AssertionError, "fresh output"):
                exec(code, {"args": args, "Path": Path})

    def test_allocation_rechecks_space_instead_of_trusting_an_earlier_submission(self):
        run = Path("/work/runs/continuation")
        config, _ = self.config(run)
        required = storage_required(config, run, 1000)
        with patch("experiments.tcs_async_rl.checkpoint_policy.shutil.disk_usage") as usage:
            usage.return_value = SimpleNamespace(free=required)
            self.assertEqual(check_storage(config, run, 1000, Path("/work"))["required_bytes"], required)
            usage.return_value = SimpleNamespace(free=required - 1)
            with self.assertRaisesRegex(RuntimeError, "Checkpoint saves require"):
                check_storage(config, run, 1000, Path("/work"))

    def test_actual_async_checkpoint_block_keeps_one_save_and_preserves_default_cadence(self):
        # Execute the driver's actual checkpoint block without its optional GPU
        # imports. This checks the caller, epoch predicate and save ordering.
        source = ast.parse(Path("train_async.py").read_text())
        train = next(node for node in source.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "train")
        loop = next(
            node
            for node in train.body
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "rollout_id"
        )
        start = next(
            i
            for i, node in enumerate(loop.body)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "external_save" for target in node.targets)
        )
        function = ast.parse("async def checkpoint_step(rollout_id): pass").body[0]
        function.body = loop.body[start : start + 2]
        misc = ast.parse(Path("miles/utils/misc.py").read_text())
        predicate = next(
            node
            for node in misc.body
            if isinstance(node, ast.FunctionDef) and node.name == "should_run_periodic_action"
        )

        async def simulate(single, deadline):
            with tempfile.TemporaryDirectory() as name:
                root = Path(name) / "checkpoints"
                root.mkdir()
                args = SimpleNamespace(
                    single_checkpoint=single,
                    save=str(root),
                    save_interval=105 if single else 5,
                    save_trigger_sentinel=str(root.parent / "request"),
                    num_rollout=105,
                    use_critic=False,
                )
                events = []

                async def save_data(step):
                    events.append(("data", step))

                async def save_model(model, step, force_sync):
                    events.append(("model", step, force_sync))
                    (root / "latest_checkpointed_iteration.txt").write_text(str(step))

                namespace = dict(
                    args=args,
                    os=os,
                    num_rollout_per_epoch=20,
                    rollout_executor=SimpleNamespace(save=save_data),
                    actor_model=object(),
                    save_training_model=save_model,
                    should_save_checkpoint=should_save_checkpoint,
                )
                module = ast.Module(body=[predicate, function], type_ignores=[])
                exec(compile(ast.fix_missing_locations(module), "actual-checkpoint-block", "exec"), namespace)
                for step in range(85, 105):
                    if step == deadline:
                        Path(args.save_trigger_sentinel).touch()
                    await namespace["checkpoint_step"](step)
                return events

        normal = asyncio.run(simulate(False, None))
        self.assertEqual([event[1] for event in normal if event[0] == "model"], [89, 94, 99, 104])
        self.assertEqual(asyncio.run(simulate(True, None)), [("data", 104), ("model", 104, True)])
        self.assertEqual(asyncio.run(simulate(True, 99)), [("data", 99), ("model", 99, True)])

    def config(self, run):
        config, training = load_configs(Path("experiments/tcs_async_rl/rl_easy_overfit_v15.json"))
        config["overrides"].update(
            single_checkpoint=True, save_interval=105, save_trigger_sentinel=str(run / "checkpoint-request")
        )
        return config, training

    def test_one_save_overrides_epoch_boundary_and_preserves_completed_deadline_checkpoint(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name) / "checkpoints"
            root.mkdir()
            args = SimpleNamespace(single_checkpoint=True, save=str(root), num_rollout=105)
            self.assertFalse(should_save_checkpoint(args, 99, external_save=False, periodic_save=True))
            self.assertTrue(should_save_checkpoint(args, 104, external_save=False, periodic_save=True))
            self.assertTrue(should_save_checkpoint(args, 102, external_save=True, periodic_save=False))
            (root / "latest_checkpointed_iteration.txt").write_text("102")
            self.assertFalse(should_save_checkpoint(args, 104, external_save=False, periodic_save=True))
            with self.assertRaisesRegex(RuntimeError, "already has"):
                should_save_checkpoint(args, 104, external_save=True, periodic_save=True)
            self.assertEqual((root / "latest_checkpointed_iteration.txt").read_text(), "102")

    def test_normal_checkpoint_cadence_is_unchanged(self):
        args = SimpleNamespace(single_checkpoint=False)
        for external in (False, True):
            for periodic in (False, True):
                self.assertEqual(
                    should_save_checkpoint(args, 99, external_save=external, periodic_save=periodic),
                    external or periodic,
                )

    def test_explicit_inference_only_run_reserves_workspace_without_training_checkpoints(self):
        run = Path("/work/runs/evaluation")
        config, _ = self.config(run)
        config.update(evaluation_only=True, scope={"optimizer_updates": 0})
        self.assertEqual(storage_required(config, run, 1000), 2000 + 20 * 2**30)
        for updates in (None, False, 1):
            config["scope"]["optimizer_updates"] = updates
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                storage_required(config, run, 1000)

    def test_checkpoint_peak_follows_verified_save_policy_and_positive_native_interval(self):
        run = Path("/work/runs/continuation")
        config, training = self.config(run)
        self.assertTrue(single_checkpoint(config, run))
        self.assertEqual(storage_required(config, run, 1000), 16000 + 20 * 2**30)
        args, _ = resolved_args(config, training, work_dir=Path("/work"), run_dir=run, run_id="test")
        argv = native_argv(args)
        self.assertIn("--single-checkpoint", argv)
        self.assertEqual(argv[argv.index("--save-interval") + 1], "105")
        self.assertEqual(args["save_trigger_sentinel"], str(run / "checkpoint-request"))
        self.assertEqual(args["num_rollout"], 105)
        old = copy.deepcopy(config)
        del old["overrides"]["single_checkpoint"]
        self.assertEqual(storage_required(old, run, 1000), 30000 + 20 * 2**30)

    def test_reject_invalid_intervals_and_foreign_sentinels_before_lowering_space_guard(self):
        run = Path("/work/runs/continuation")
        config, _ = self.config(run)
        for key, value in (
            ("save_interval", 0),
            ("save_interval", None),
            ("save_trigger_sentinel", "/work/runs/source/request"),
        ):
            broken = copy.deepcopy(config)
            broken["overrides"][key] = value
            with self.assertRaises(ValueError):
                storage_required(broken, run, 1000)


if __name__ == "__main__":
    unittest.main()
