"""Read one metric row per optimizer update from native events, before W&B merging.

Offline actor and rollout processes own separate W&B history counters. Syncing
those streams into one run can misassign the shared rollout/step field. Native
events carry the optimizer rollout ID independently of those history counters.
"""

import argparse
import fcntl
import hashlib
import json
import math
import sys
import time
from pathlib import Path

from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rl_artifacts import _atomic_bytes
from experiments.tcs_async_rl.rl_smoke import initial_optimizer_updates
from experiments.tcs_async_rl.run_setup import provenance_config, publish_run_setup

PUBLIC_TRAINING_ARGUMENTS = frozenset("""
    accumulate_allreduce_grads_in_fp32 actor_num_gpus_per_node actor_num_nodes
    adam_beta1 adam_beta2 advantage_estimator apply_chat_template apply_chat_template_kwargs
    async_data_buffer_capacity_factor async_max_concurrent_samples async_unused_samples_handler
    attention_backend attention_dropout attention_softmax_in_fp32 balance_data bf16 calculate_per_token_loss ckpt_format clip_grad colocate context_parallel_size
    custom_generate_function_path custom_reward_post_process_path custom_rollout_log_function_path dynamic_sampling_filter_path
    enable_mtp_training entropy_coef eps_clip eps_clip_high fully_async global_batch_size group_rm grpo_std_normalization
    hidden_dropout kl_coef kl_loss_coef kl_loss_type linear_attention_backend lm_head_logits_dtype log_probs_backend
    log_probs_chunk_size lr lr_decay_style max_position_embeddings max_tokens_per_gpu
    max_weight_staleness mtp_detach_heads mtp_loss_scaling_factor mtp_num_layers n_samples_per_prompt normalize_advantages
    num_gpus_per_node num_rollout num_steps_per_rollout no_save_optim no_save_rng no_load_optim no_load_rng finetune observe_training_entropy observe_update_direction_steps
    offload_train offload_rollout offload_rollout_level optimizer over_sampling_batch_size pause_generation_mode pipeline_model_parallel_size policy_loss_type
    recompute_granularity recompute_method recompute_num_layers rollout_batch_size
    rollout_max_context_len rollout_max_response_len rollout_num_gpus rollout_num_gpus_per_engine
    rollout_sample_filter_path rollout_shuffle rollout_skip_special_tokens rollout_temperature rollout_top_k rollout_top_p
    rm_type reward_key eval_reward_key
    reset_rollout_state rewards_normalization rollout_seed save_interval seed seq_length sequence_parallel
    sglang_attention_backend sglang_context_length sglang_decode_attention_backend sglang_dtype
    sglang_disable_cuda_graph sglang_disable_radix_cache sglang_enable_deterministic_inference sglang_enable_fp32_lm_head sglang_enable_prefill_only_deterministic_inference
    sglang_enable_prefill_weight_versions sglang_kv_cache_dtype sglang_max_running_requests
    sglang_language_only sglang_linear_attn_backend sglang_linear_attn_prefill_backend sglang_linear_attn_decode_backend
    sglang_prefill_attention_backend sglang_sampling_backend
    sglang_mem_fraction_static single_checkpoint skip_actor_forward_only tensor_model_parallel_size
    stop_after_save_trigger train_backend use_checkpoint_opt_param_scheduler use_distributed_optimizer use_dynamic_batch_size
    update_weights_interval use_kl_loss use_rollout_logprobs use_sampling_support_replay weight_decay
    """.split())

CURATED_METRICS = {
    "return/train": "rollout/episode_raw_reward",
    "return/quality_normalized": "rollout/cap_penalty/quality_normalized",
    "return/cap_fraction": "rollout/cap_penalty/cap_fraction",
    "return/cap_cost": "rollout/cap_penalty/cap_cost_mean",
    "policy/cap_advantage_abs_mean": "rollout/cap_penalty/cap_advantage_abs_mean",
    "policy/cap_advantage_abs_max": "rollout/cap_penalty/cap_advantage_abs_max",
    "policy/combined_advantage_std": "rollout/cap_penalty/combined_advantage_std",
    "policy/entropy": "train/full_policy_entropy",
    "policy/reference_kl": "train/kl_loss",
    "policy/rollout_mismatch": "train/train_rollout_kl",
    "policy/gradient_norm": "train/grad_norm",
    "policy/max_weight_age": "rollout/fully_async/max_staleness",
    "countdown/solve_rate": "rollout/countdown/solvable_solve_rate",
    "countdown/correct_give_up_rate": "rollout/countdown/impossible_give_up_rate",
    "countdown/false_give_up_rate": "rollout/countdown/false_give_up_rate",
    "countdown/terminal_varied_groups": "rollout/countdown/terminal_varied_group_fraction",
    "countdown/mean_calls": "rollout/countdown/mean_tool_calls",
    "countdown/unique_valid_expressions": "rollout/countdown/mean_unique_valid_expressions",
    "countdown/repeated_check_fraction": "rollout/countdown/mean_exact_repeated_check_fraction",
}


def training_log_config(directory, resolved):
    """Publish actual launcher settings through a positive list, never credentials."""
    path = directory / "approved-config.json"
    approved = json.loads(path.read_text()) if path.exists() else {}
    scope = approved.get("scope", {})
    validated = directory / "validated-native-arguments.json"
    arguments = json.loads(validated.read_text())["validated"] if validated.exists() else resolved["args"]
    submission_path = directory / "submission.json"
    submission = json.loads(submission_path.read_text()) if submission_path.exists() else {}
    engine_fields = {"attention_backend", "prefill_attention_backend", "decode_attention_backend",
                     "enable_deterministic_inference", "enable_fp32_lm_head", "dtype", "kv_cache_dtype",
                     "sampling_backend", "tp_size", "dp_size", "context_length", "random_seed", "disable_radix_cache", "disable_cuda_graph"}
    engine = next((row["server_info"] for row in _complete_rows(directory / "events/inference_controller.jsonl")
                   if row["type"] == "engine_env_report"), {})
    result = {
        **provenance_config(directory, resolved, approved),
        "native_metrics_source": "VM single writer",
        "training": {name: value for name, value in arguments.items() if name in PUBLIC_TRAINING_ARGUMENTS},
        "training_arguments_source": (
            "validated-native-arguments.json:validated" if validated.exists() else "resolved-config.json:args"
        ),
        "inference_engine": {key: value for key, value in engine.items() if key in engine_fields},
        "resolved_config_sha256": hashlib.sha256(
            (directory / "resolved-config.json").read_bytes()
        ).hexdigest(),
        "judge": {
            key: resolved.get("judge", {}).get(key)
            for key in ("primary_model", "reasoning_effort", "max_completion_tokens")
        },
        "judge_prompt_sha256": resolved.get("judge_prompt_sha256"),
        "dataset_sha256": resolved.get("dataset_sha256"),
        "question_set_key": resolved.get("question_key"),
        "question_count": resolved.get("question_count"),
        "run_limits": {
            "walltime": approved.get("allocation", {}).get("walltime"),
            "maximum_gpu_hours": scope.get("maximum_gpu_hours"),
            "judge_usd_cap": scope.get("judge_usd_cap"),
            "walltime_seconds": submission.get("walltime_seconds"),
            "finalization_margin_seconds": approved.get("finalization_margin_seconds"),
            "authorization_file": approved.get("authorization_file"),
            **{
                name: value
                for name, value in approved.get("resource_stop", {}).items()
                if name in ("walltime_margin_seconds", "judge_stop_usd")
            },
        },
        "gradient_accumulation": "Dynamic token batches; actual count is audit/train/num_microbatches per update",
    }
    early_save = directory / 'early-finalization-request.json'
    if early_save.exists():
        requested = json.loads(early_save.read_text())
        result['run_limits']['early_checkpoint_request'] = {
            key: requested[key] for key in ('checked_at_utc', 'reserve_seconds', 'remaining_seconds', 'reason')
        }
    inference_runtime = directory / 'inference-runtime.json'
    if inference_runtime.exists():
        result['inference_runtime'] = json.loads(inference_runtime.read_text())
    if resolved.get("benchmark") in ("gsm8k", "countdown"):
        result.update(
            benchmark=resolved["benchmark"], arm=resolved["arm"], model=approved["model"], data=approved["data"],
            reward_definition=approved.get("reward_definition", "Native math checker: boxed numeric answer equivalence, reward0 or1. No API judge."),
            reward_settings=approved.get("reward"),
            benchmark_settings={key: approved[key] for key in ("shared", "arms", "partitions", "generation_limits")
                                if key in approved},
        )
    return result


def published_optimizer_steps(directory, *, allow_pending):
    path = directory / "events/main.jsonl"
    if not path.exists():
        return set()
    lines = path.read_text().splitlines()
    published = set()
    for position, line in enumerate(lines):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            if allow_pending and position == len(lines) - 1:
                continue
            raise
        if event["type"] == "inference_engine_weight_checksum":
            published.add(event["rollout_id"])
    return published


def read_native_metrics(directory, *, allow_pending=False, require_publication=False):
    # Restoring a checkpoint also restores its historical event files. The
    # reviewed checkpoint owns the boundary between inherited and new updates.
    config_path = directory / "approved-config.json"
    approved = json.loads(config_path.read_text()) if config_path.exists() else {}
    initial = initial_optimizer_updates(approved)
    rows = {}
    sources = ["actor_cell00000_rank00000.jsonl", "rollout_executor.jsonl"]
    for name in sources:
        path = directory / "events" / name
        if allow_pending and not path.exists():
            continue
        lines = path.read_text().splitlines()
        for position, line in enumerate(lines):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if allow_pending and position == len(lines) - 1:
                    continue
                raise
            if event["type"] != "metric":
                continue
            metrics = event["metrics"]
            if approved.get("benchmark") in ("gsm8k", "countdown"):
                metrics = {key: value for key, value in metrics.items() if not key.startswith("eval/")}
            if not metrics:
                continue
            step = event["rollout_id"]
            if step is None:
                if {"train/pg_loss", "rollout/episode_raw_reward"} & metrics.keys():
                    raise ValueError("Optimizer or training-reward metric has no optimizer rollout ID")
                continue  # Startup timings and baseline evals are not optimizer updates.
            if step < initial:
                continue
            row = rows.setdefault(step, {"optimizer_step": step})
            for key, value in metrics.items():
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    continue
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite native metric at step {step}: {key}")
                if key.endswith("/step") and value != step:
                    raise ValueError(f"Native metric axis disagrees at step {step}: {key}")
                if key in row and row[key] != value:
                    raise ValueError(f"Conflicting native metric at step {step}: {key}")
                row[key] = value
    observed = sorted(rows)
    published = (
        published_optimizer_steps(directory, allow_pending=allow_pending)
        if require_publication
        else set(observed)
    )
    if allow_pending:
        complete = []
        required = {"train/pg_loss", "rollout/episode_raw_reward"}
        if require_publication:
            required.add("perf/update_weights_time")
        for step in observed:
            if not required <= rows[step].keys() or step not in published:
                break
            complete.append(step)
        observed = complete
        if not observed:
            return []
    if not observed or observed != list(range(observed[0], observed[-1] + 1)):
        raise ValueError("Native optimizer steps are missing or noncontiguous")
    for step in observed:
        if "train/pg_loss" not in rows[step] or "rollout/episode_raw_reward" not in rows[step]:
            raise ValueError(f"Missing optimizer or rollout metrics at step {step}")
        if step not in published:
            raise ValueError(f"Missing actual weight publication at step {step}")
    cache, inputs = directory / "consumed-summary-cache.json", directory / "input.json"
    require_trace = config_path.exists() and json.loads(config_path.read_text()).get(
        "require_consumed_trace_for_metrics", False
    )
    if require_trace and not (cache.exists() and inputs.exists()):
        if allow_pending:
            return []
        raise ValueError("Native metrics require verified consumed traces before publication")
    if cache.exists() and inputs.exists():
        bundle = json.loads(inputs.read_text())
        difficulties = {question_key(row): row["difficulty"] for row in bundle.get("questions", [])}
        extra = diagnostic_rollout_metrics(json.loads(cache.read_text()), difficulties)
        if require_trace:
            ready = []
            for step in observed:
                if step not in extra:
                    if not allow_pending:
                        raise ValueError("Native metrics are missing a verified consumed trace")
                    break
                ready.append(step)
            observed = ready
        for step in observed:
            rows[step].update(extra.get(step, {}))
    if approved.get("benchmark") == "countdown":
        for step in observed:
            summary_path = directory / "training-summaries" / f"{step:06d}.json"
            if not summary_path.exists():
                if allow_pending:
                    return [rows[prior] for prior in observed if prior < step]
                raise ValueError("Countdown optimizer point lacks its replayed outcome summary")
            summary = json.loads(summary_path.read_text())
            rows[step].update({f"rollout/countdown/{key}": value for key, value in summary["metrics"].items()})
            rows[step]["rollout/countdown/varied_group_fraction"] = summary["varied_groups"] / summary["groups"]
            rows[step]["rollout/countdown/terminal_varied_group_fraction"] = summary["terminal_varied_groups"] / summary["groups"]
    if approved.get("benchmark") in ("gsm8k", "countdown"):
        for step in observed:
            path = directory / "training-summaries" / f"{step:06d}.json"
            if path.exists():
                summary = json.loads(path.read_text())
                if "duplicate_fraction" in summary:
                    rows[step]["rollout/duplicate_fraction"] = summary["duplicate_fraction"]
    return [rows[step] for step in observed]


def diagnostic_rollout_metrics(cache, difficulties):
    """Separate difficulty mix and within-group variation using verified consumed traces."""
    output, seen = {}, set()
    summaries = sorted((value["summary"] for value in cache.values()), key=lambda r: r["rollout_ids"][0])
    for summary in summaries:
        step = summary["rollout_ids"][0]
        metrics = {}
        for level in sorted(set(difficulties.values())):
            questions = [
                value for key, value in summary["by_question"].items() if difficulties.get(key) == level
            ]
            scores = [score for value in questions for score in value["scores"]]
            if scores:
                prefix = f"rollout/by_difficulty/{level}"
                metrics.update(
                    {
                        f"{prefix}/raw_reward": sum(scores) / len(scores),
                        f"{prefix}/samples": len(scores),
                        f"{prefix}/full_credit_fraction": scores.count(7) / len(scores),
                        f"{prefix}/zero_fraction": scores.count(0) / len(scores),
                        f"{prefix}/cap_fraction": sum(value["capped"] for value in questions) / len(scores),
                    }
                )
        groups = summary.get("prompt_groups", [])
        if groups:
            metrics["rollout/constant_reward_group_fraction"] = sum(
                not row["varied_rewards"] for row in groups
            ) / len(groups)
        seen.update(summary["by_question"])
        metrics["rollout/unique_questions_seen"] = len(seen)
        if difficulties:
            metrics["rollout/corpus_coverage_fraction"] = len(seen) / len(difficulties)
        output[step] = metrics
    return output


def compare_wandb(native, history, *, metric, step_key):
    expected = {(row["optimizer_step"], row[metric]) for row in native}
    observed = [(row.get(step_key), row[metric]) for row in history if row.get(metric) is not None]
    return {
        "metric": metric,
        "native_points": len(expected),
        "wandb_points": len(observed),
        "missing_or_misassigned_native_steps": sorted(
            step for step, value in expected if (step, value) not in observed
        ),
        "misassigned_points": [
            {"step": step, "value": value} for step, value in observed if (step, value) not in expected
        ],
    }


def publish_audit(native, run, *, curated=False):
    """Append corrected, separately named metrics through one VM writer.

    The caller owns authentication and preserves the scheduler's terminal state.
    Never overwrite the original producer series or reuse their history counters.
    """
    run.define_metric("audit/optimizer_step")
    run.define_metric("audit/*", step_metric="audit/optimizer_step")
    if curated:
        for section in ("return", "policy", "countdown"):
            run.define_metric(section + "/*", step_metric="audit/optimizer_step")
    for row in native:
        point = {"audit/" + key: value for key, value in row.items()}
        if curated:
            point.update({target: row[source] for target, source in CURATED_METRICS.items() if source in row})
        run.log(point)


def _complete_rows(path):
    return (
        [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]
        if path.exists()
        else []
    )


def _shared_judge_calls(directory):
    calls = {}
    for row in _complete_rows(directory / "judging/budget.jsonl"):
        call = calls.setdefault(row["call_id"], {"usd": 0, "settled": False})
        call["usd"] += row["usd_delta"]
        call["settled"] |= row["event"] == "settled"
    return calls


def judge_finalization_status(directory):
    """Keep the scorer alive until paid attempts and their receipts have drained.

    An HTTP failure without usage can retain its reservation permanently. Its
    completed attempt receipt proves it is no longer in flight, without releasing
    that conservative spending reservation. The quiet interval covers retry gaps
    (at most 30 seconds) and writes immediately after budget settlement.
    """
    ledger = directory / "judging/budget.jsonl"
    if not ledger.exists():
        return {"finalization_pending": False}
    outstanding = {key for key, call in _shared_judge_calls(directory).items() if not call["settled"]}
    if outstanding:
        for path in (directory / "judging").rglob("*-attempt*.json"):
            try:
                receipt = json.loads(path.read_text())
            except json.JSONDecodeError:
                # The service may still be writing this attempt.
                continue
            identity = (
                f"{receipt['identity']}-{int(receipt['swapped'])}-"
                f"{receipt['request_sha256'][:12]}-{receipt['attempt']}"
            )
            outstanding.discard(identity)
    quiet_seconds = max(0, time.time() - ledger.stat().st_mtime)
    return {
        "finalization_pending": bool(outstanding) or quiet_seconds < 60,
        "judge_attempts_without_receipts": len(outstanding),
        "judge_ledger_quiet_seconds": quiet_seconds,
    }


def live_status_summary(directory, native, scheduler_state):
    """Derive status cards from completed save receipts and the shared ledger.

    Status belongs in summary, not in extra optimizer history rows. A reservation
    is not settled spending. An inherited checkpoint is not a new saved update.
    """
    approved = directory / "approved-config.json"
    initial = initial_optimizer_updates(json.loads(approved.read_text())) if approved.exists() else 0

    saves = _complete_rows(directory / "checkpoint-retention.jsonl")
    latest = max([initial - 1, *(row["rollout_id"] for row in saves)])
    calls = _shared_judge_calls(directory)
    reserve_path = directory / "operational-save-reserve.json"
    reserve = (
        {
            "monitor/operational_walltime_save_reserve_seconds": json.loads(reserve_path.read_text())[
                "walltime_save_reserve_seconds"
            ]
        }
        if reserve_path.exists()
        else {}
    )
    result = {
        "monitor/slurm_state": scheduler_state,
        "monitor/completed_updates": len(native),
        "monitor/saved_total_optimizer_updates": latest + 1,
        "monitor/new_durable_updates": latest + 1 - initial,
        "monitor/shared_judge_settled_usd": sum(call["usd"] for call in calls.values() if call["settled"]),
        "monitor/shared_judge_spent_reserved_usd": sum(call["usd"] for call in calls.values()),
        "monitor/shared_judge_pending_calls": sum(not call["settled"] for call in calls.values()),
        **reserve,
    }
    if approved.exists() and json.loads(approved.read_text()).get("benchmark") in ("gsm8k", "countdown"):
        from experiments.tcs_async_rl.gsm8k_wandb import status_summary

        result.update(status_summary(directory))
    return result


def sync_terminal_audit(directory, output):
    # W&B is optional for local evidence reads and CPU tests. Only this VM
    # publishing command loads the SDK and its normal existing authentication.
    import wandb

    config = json.loads((directory / "resolved-config.json").read_text())
    args = config["args"]
    run_path = f"{args['wandb_team']}/{args['wandb_project']}/{config['run_id']}"
    before = wandb.Api().run(run_path)
    if before.state not in ("failed", "finished"):
        raise ValueError(
            "This recovery command requires a failed or finished W&B run whose state it can preserve"
        )
    native = read_native_metrics(directory)
    digest = hashlib.sha256(json.dumps(native, sort_keys=True).encode()).hexdigest()
    if before.summary.get("audit/native_metrics_sha256") != digest:
        client_directory = output.parent / ".wandb-clients" / output.name
        client_directory.mkdir(parents=True, exist_ok=True)
        run = wandb.init(
            entity=args["wandb_team"],
            project=args["wandb_project"],
            id=config["run_id"],
            resume="must",
            dir=str(client_directory),
            # CoreWeave rejects switching an existing ordinary offline history
            # to shared mode (HTTP 409). Resume one writer at the history tail.
            settings=wandb.Settings(mode="online"),
        )
        try:
            publish_audit(native, run)
            run.summary["audit/native_metrics_sha256"] = digest
            run.summary["audit/source"] = (
                "Native event JSON, joined by optimizer rollout ID through one VM writer"
            )
        finally:
            run.finish(exit_code=0 if before.state == "finished" else 1)
    expected = [(row["optimizer_step"], row["rollout/episode_raw_reward"]) for row in native]
    for attempt in range(6):
        # History indexing can lag a successful finish. Retry fresh reads,
        # without resending points or declaring an unverified upload successful.
        after = wandb.Api().run(run_path)
        observed = list(
            after.scan_history(
                keys=["audit/optimizer_step", "audit/rollout/episode_raw_reward"], use_cache=False
            )
        )
        actual = [
            (row["audit/optimizer_step"], row["audit/rollout/episode_raw_reward"])
            for row in observed
            if row.get("audit/optimizer_step") is not None
            and row.get("audit/rollout/episode_raw_reward") is not None
        ]
        if actual == expected and after.state == before.state:
            break
        if attempt < 5:
            time.sleep(2)
    else:
        raise RuntimeError("Corrected W&B history or original terminal state failed readback verification")
    receipt = {
        "url": after.url,
        "state_before": before.state,
        "state_after": after.state,
        "native_metrics_sha256": digest,
        "verified_points": len(actual),
        "reward_metric": "audit/rollout/episode_raw_reward",
        "x_axis": "audit/optimizer_step",
    }
    (output / "wandb-corrected-metrics.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def sync_live_audit(directory, output, scheduler_state):
    """Publish only complete native steps, preserving live W&B run state.

    The VM is the sole online writer. AMD's independent offline streams stay
    archived without being merged into this history. A local lock serializes
    monitor retries. API readback owns the publication cursor.
    """
    import wandb

    config_path = directory / "resolved-config.json"
    terminal = scheduler_state not in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "UNKNOWN")
    drain = judge_finalization_status(directory) if terminal else {"finalization_pending": False}
    close_run = terminal and not drain["finalization_pending"]
    native = read_native_metrics(directory, allow_pending=True, require_publication=not terminal)
    if not config_path.exists() or not native:
        return {"phase": "waiting_for_first_complete_update", "verified_points": 0, **drain}
    config = json.loads(config_path.read_text())
    args = config["args"]
    # Keep the single online writer separate from AMD's offline producer IDs.
    online_id = config["run_id"] + "-native"
    path = f"{args['wandb_team']}/{args['wandb_project']}/{online_id}"
    receipt_path = output / "wandb-live-metrics.json"
    submitted_path = output / "wandb-submitted-metrics.json"
    with (output / "wandb-live-metrics.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        submitted = json.loads(submitted_path.read_text()) if submitted_path.exists() else {}
        last_verified = previous.get("last_verified_optimizer_step", native[0]["optimizer_step"] - 1)
        last = max(last_verified, submitted.get("last_submitted_optimizer_step", last_verified))
        pending = [row for row in native if row["optimizer_step"] > last]
        # Long rollout gaps can outlive the server's SDK heartbeat lease. Refresh
        # the same serialized client without appending another history point.
        heartbeat_due = not terminal and time.time() - submitted.get("last_heartbeat_unix", 0) >= 120
        if not pending and not terminal and last_verified == last and not heartbeat_due:
            return previous
        if pending or terminal or heartbeat_due:
            client_directory = output.parent / ".wandb-clients" / output.name
            client_directory.mkdir(parents=True, exist_ok=True)
            log_config = training_log_config(directory, config)
            run = wandb.init(
                entity=args["wandb_team"],
                project=args["wandb_project"],
                id=online_id,
                resume="allow",
                dir=str(client_directory),
                config=log_config,
                allow_val_change=True,
                settings=wandb.Settings(mode="online", x_update_finish_state=close_run),
            )
            if (previous or submitted) and not run.resumed:
                run.finish(exit_code=1)
                raise RuntimeError("Live metric publication did not resume its existing run")
            try:
                run.config.update(log_config, allow_val_change=True)
                publish_run_setup(run, directory, log_config)
                publish_audit(pending, run, curated=config.get("benchmark") in ("gsm8k", "countdown"))
                delivered_evaluations = None
                if config.get("benchmark") in ("gsm8k", "countdown"):
                    from experiments.tcs_async_rl.gsm8k_wandb import publish_evaluations

                    delivered_evaluations = publish_evaluations(run, directory)
                run.summary.update(live_status_summary(directory, native, scheduler_state))
                run.summary["monitor/finalization_pending"] = drain["finalization_pending"]
            finally:
                run.finish(exit_code=0 if not close_run or scheduler_state == "COMPLETED" else 1)
            if delivered_evaluations is not None:
                from experiments.tcs_async_rl.gsm8k_wandb import acknowledge_evaluations

                acknowledge_evaluations(directory, delivered_evaluations)
            # SDK success and API verification are separate acknowledgements.
            # Persist delivery before waiting for indexing, so monitor retries
            # do not resend a successful upload whose readback was delayed.
            _atomic_bytes(
                submitted_path,
                (
                    json.dumps(
                        {
                            "last_submitted_optimizer_step": native[-1]["optimizer_step"],
                            "last_heartbeat_unix": time.time(),
                        }
                    )
                    + "\n"
                ).encode(),
            )
        expected = [(row["optimizer_step"], row["rollout/episode_raw_reward"]) for row in native]
        expected_state = (
            ("finished" if scheduler_state == "COMPLETED" else "failed") if close_run else "running"
        )
        # The server's history index can lag SDK upload by tens of seconds.
        # Keep one upload and retry reads instead of republishing its points.
        for attempt in range(12):
            remote = wandb.Api().run(path)
            observed = list(
                remote.scan_history(
                    keys=["audit/optimizer_step", "audit/rollout/episode_raw_reward"], use_cache=False
                )
            )
            actual = [
                (row["audit/optimizer_step"], row["audit/rollout/episode_raw_reward"])
                for row in observed
                if row.get("audit/optimizer_step") is not None
                and row.get("audit/rollout/episode_raw_reward") is not None
            ]
            # A retry after a lost acknowledgement may repeat an identical
            # point. Verify unique coordinates and reject conflicting values.
            observed_values = {}
            for step, value in actual:
                if step in observed_values and observed_values[step] != value:
                    raise RuntimeError("Conflicting W&B values at one optimizer step")
                observed_values[step] = value
            if sorted(observed_values.items()) == expected and remote.state == expected_state:
                break
            if attempt < 11:
                time.sleep(3)
        else:
            indexed = sorted(observed_values.items())
            if (
                not close_run
                and remote.state == expected_state
                and indexed == expected[: len(indexed)]
                and len(indexed) >= previous.get("verified_points", 0)
            ):
                # A delivered new row may take longer than this bounded read
                # window to enter the server's index. Keep its delivery receipt
                # and the old verified cursor. The next poll verifies it without
                # sending it again. Terminal closure still requires every row.
                return {
                    "phase": "waiting_for_history_index",
                    "verified_points": previous.get("verified_points", 0),
                    "indexed_points": len(indexed),
                    "expected_points": len(expected),
                    "wandb_state": remote.state,
                    "url": remote.url,
                    **drain,
                }
            raise RuntimeError(
                f"Live W&B readback failed: {len(observed_values)}/{len(expected)} steps, "
                f"state {remote.state!r}, expected {expected_state!r}"
            )
        receipt = {
            "url": remote.url,
            "verified_points": len(observed_values),
            "history_rows": len(actual),
            "last_verified_optimizer_step": native[-1]["optimizer_step"],
            "scheduler_state": scheduler_state,
            "wandb_state": remote.state,
            "native_metrics_sha256": hashlib.sha256(json.dumps(native, sort_keys=True).encode()).hexdigest(),
            **drain,
        }
        if drain["finalization_pending"]:
            receipt["phase"] = "waiting_for_judge_receipts"
        _atomic_bytes(receipt_path, (json.dumps(receipt, indent=2) + "\n").encode())
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scheduler-state")
    cli = parser.parse_args()
    cli.output.mkdir(parents=True, exist_ok=True)
    result = (
        sync_live_audit(cli.run_directory, cli.output, cli.scheduler_state)
        if cli.scheduler_state
        else sync_terminal_audit(cli.run_directory, cli.output)
    )
    print(json.dumps(result, indent=2))
    if result.get("finalization_pending"):
        # The owning supervisor retries finalization, retaining its scorer and
        # tunnel children. A successful return would let it terminate them.
        sys.exit(75)


if __name__ == "__main__":
    main()
