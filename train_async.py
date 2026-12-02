import asyncio
import logging
import os
from functools import partial

from miles.backends.training_utils.weight_update.initial_check import check_initial_weight_update

from miles.ray.placement_group import (
    create_rollout_components,
    create_training_models,
    maybe_start_api_server,
    update_weights,
)
from miles.ray.rollout.eval_dispatch import EvalDispatcher
from miles.utils.arguments import parse_args, validate_async_off_policy_correction
from miles.utils.async_utils import Disposer, eager_create_task, with_disposer
from miles.utils.checkpoint_policy import should_save_checkpoint
from miles.utils.data import remove_rollout_data_refs, remove_train_output_refs
from miles.utils.ft_utils.mini_ft_controller import maybe_start_mini_ft_controller
from miles.utils.misc import should_run_periodic_action
from miles.utils.orchestration_utils import init_orchestration_script

logger = logging.getLogger(__name__)


# The framework supports other asynchronous approaches such as fully async (see miles/rollout/fully_async_rollout.py).
async def train(args, *, disposer: Disposer):
    assert not args.colocate or args.fully_async, "Colocation is only supported for async training with --fully-async."
    validate_async_off_policy_correction(args)
    _worker_manager = init_orchestration_script(args, disposer=disposer)

    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    inference_controller, rollout_executor, num_rollout_per_epoch = await create_rollout_components(args)
    disposer.add(inference_controller, rollout_executor)

    # create the actor and critic models
    actor_model, critic_model = await create_training_models(args, rollout_executor)
    disposer.add(critic_model, actor_model)

    maybe_start_api_server(args, trainer_models={"actor": actor_model}, inference_controller=inference_controller)
    maybe_start_mini_ft_controller(args)

    # always update weight first so that sglang has the loaded weights from training.
    await update_weights(args, actor_model, rollout_executor, inference_controller)

    await check_initial_weight_update(
        args,
        inference_controller=inference_controller,
        republish_weights=partial(update_weights, args, actor_model, rollout_executor, inference_controller),
    )

    if args.offload_rollout:
        await inference_controller.onload_kv()

    eval_dispatcher = EvalDispatcher(args, actor_model, rollout_executor)
    disposer.add(eval_dispatcher.drain)

    if args.eval_interval is not None and not args.skip_eval_before_train:
        await inference_controller.prepare_eval()
        if args.start_rollout_id == 0:
            await eval_dispatcher.dispatch(0, hf_dir=args.hf_checkpoint)
        else:
            await eval_dispatcher.dispatch(args.start_rollout_id - 1)

    async def save_training_model(model, rollout_id, force_sync):
        if args.use_critic and args.offload_train:
            await model.onload()
        await model.save_model(rollout_id, force_sync=force_sync)
        if args.use_critic and args.offload_train:
            await model.offload()

    async def offload_train():
        if args.use_critic:
            return
        if args.offload_train:
            await actor_model.offload()
        else:
            await actor_model.clear_memory()

    async def prepare_and_generate(rollout_id):
        await inference_controller.prepare_rollout(rollout_id)
        return await rollout_executor.get(rollout_id)

    last_trained_rollout_id = None

    async def preserve_on_rollout_failure(operation):
        # Only the driver awaits this wrapper, outside any optimizer call. A
        # failed lookahead is observed after the current actor step completes.
        try:
            return await operation
        except (Exception, asyncio.CancelledError):
            if getattr(args, "save_on_rollout_failure", False) and last_trained_rollout_id is not None:
                try:
                    should_save_checkpoint(args, last_trained_rollout_id, external_save=True, periodic_save=False)
                    logger.error("Rollout retrieval failed; saving completed rollout_id=%d", last_trained_rollout_id)
                    await rollout_executor.save(last_trained_rollout_id)
                    await save_training_model(actor_model, last_trained_rollout_id, force_sync=True)
                except Exception:
                    # Keep the original rollout failure as the primary error.
                    logger.exception("Failed to preserve the completed actor after rollout failure")
            raise

    # async train loop.
    rollout_data_next_future = await preserve_on_rollout_failure(
        eager_create_task(prepare_and_generate(args.start_rollout_id))
    )
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        # Sync the last generation
        if rollout_data_next_future is not None:
            rollout_data_curr_ref = await preserve_on_rollout_failure(rollout_data_next_future)

        has_next_rollout = rollout_id + 1 < args.num_rollout
        weight_update_due = (rollout_id + 1) % args.update_weights_interval == 0

        # A fully-async producer keeps generating without a pending get(). When
        # weights will change, defer the next drain so it uses the new version.
        defer_next_drain = args.fully_async and has_next_rollout and weight_update_due
        if args.colocate:
            await inference_controller.pause_generation(mode=args.pause_generation_mode)
            await inference_controller.flush_cache()
            if args.offload_rollout:
                await inference_controller.offload_kv()
                await inference_controller.offload_weights()
        else:
            # Start the next rollout early.
            if has_next_rollout and not defer_next_drain:
                rollout_data_next_future = await preserve_on_rollout_failure(
                    eager_create_task(prepare_and_generate(rollout_id + 1))
                )

        if args.use_critic:
            values = await critic_model.train(rollout_id, rollout_data_curr_ref)
            if args.offload_train:
                await critic_model.offload()
            if rollout_id >= args.num_critic_only_steps:
                await actor_model.train(rollout_id, rollout_data_curr_ref, external_data=values)
                if args.offload_train:
                    await actor_model.offload()
            remove_train_output_refs(values)
        else:
            await actor_model.train(rollout_id, rollout_data_curr_ref)
        last_trained_rollout_id = rollout_id
        remove_rollout_data_refs(args, rollout_data_curr_ref)

        external_save = args.save_trigger_sentinel is not None and os.path.exists(args.save_trigger_sentinel)
        if should_save_checkpoint(
            args,
            rollout_id,
            external_save=external_save,
            periodic_save=should_run_periodic_action(
                rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
            ),
        ):
            force_sync = external_save or rollout_id == args.num_rollout - 1
            # Publish the model checkpoint only after its rollout state is durable.
            await rollout_executor.save(rollout_id)
            await save_training_model(actor_model, rollout_id, force_sync)
            if args.use_critic:
                await save_training_model(critic_model, rollout_id, force_sync)
            if external_save:
                os.remove(args.save_trigger_sentinel)
        stop_after_save = external_save and getattr(args, "stop_after_save_trigger", False)

        if args.colocate:
            await offload_train()
            if args.offload_rollout:
                await inference_controller.onload_weights()
        if weight_update_due or stop_after_save:
            if not args.fully_async:
                # sync generate before update weights to prevent update weight in the middle of generation
                rollout_data_curr_ref = (await x) if (x := rollout_data_next_future) is not None else None
                rollout_data_next_future = None
            await update_weights(args, actor_model, rollout_executor, inference_controller, rollout_id=rollout_id)
            if defer_next_drain and not args.colocate and not stop_after_save:
                rollout_data_next_future = await preserve_on_rollout_failure(
                    eager_create_task(prepare_and_generate(rollout_id + 1))
                )
        if args.colocate:
            if args.offload_rollout:
                await inference_controller.onload_kv()
            await inference_controller.continue_generation()
            if rollout_id + 1 < args.num_rollout and not stop_after_save:
                rollout_data_next_future = await preserve_on_rollout_failure(
                    eager_create_task(prepare_and_generate(rollout_id + 1))
                )

        if stop_after_save:
            logger.info("Requested checkpoint saved and published at rollout_id=%d, exiting", rollout_id)
            break

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch, args.num_rollout):
            await inference_controller.prepare_eval()
            await eval_dispatcher.dispatch(rollout_id, force=rollout_id == args.num_rollout - 1)

        if (
            args.debug_exit_after_rollout is not None
            and (rollout_id - args.start_rollout_id + 1) >= args.debug_exit_after_rollout
        ):
            logger.info(
                "debug_exit_after_rollout=%d reached at rollout_id=%d, exiting",
                args.debug_exit_after_rollout,
                rollout_id,
            )
            break


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(with_disposer(train, args))
