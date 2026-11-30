"""Opt-in TCS cap contribution after the existing question-wise normalization.

The coefficient is in advantage units. Judge rewards remain unchanged.
Runtime imports stay inside callbacks so CPU launch validation needs no Ray.
"""

import copy
import math
import statistics

from experiments.tcs_async_rl.rl_artifacts import log_rollout as export_rollout

PROTOCOL = "tcs_centered_cap_advantage_v1"
COEFFICIENT = 0.05
POST_PROCESS_PATH = "experiments.tcs_async_rl.cap_penalty.post_process"
LOG_PATH = "experiments.tcs_async_rl.cap_penalty.log_rollout"
METADATA_KEY = "tcs_cap_penalty"


def settings():
    return {
        "protocol": PROTOCOL,
        "coefficient": COEFFICIENT,
        "coefficient_units": "advantage",
        "formula": "existing_quality_advantage - coefficient * (capped - question_group_cap_fraction)",
        "quality_reward_range": [0, 7],
        "cap_source": "Sample.status == truncated; not response length",
        "post_process_path": POST_PROCESS_PATH,
        "log_path": LOG_PATH,
    }


def _validate_normalization(*, estimator, center_rewards, standardize_quality, standardize_advantages):
    if estimator != "grpo" or not center_rewards or not standardize_quality:
        raise ValueError("TCS cap contribution requires the existing GRPO quality centering and standardization")
    if standardize_advantages:
        raise ValueError("TCS cap contribution forbids later advantage standardization, which would amplify its cost")


def validate_launch_args(arguments):
    """Validate the merged launcher arguments before model or rollout startup."""
    post_process_path = arguments.get("custom_reward_post_process_path")
    log_path = arguments.get("custom_rollout_log_function_path")
    if post_process_path != POST_PROCESS_PATH and log_path != LOG_PATH:
        return
    if post_process_path != POST_PROCESS_PATH or log_path != LOG_PATH:
        raise ValueError("TCS cap contribution requires both its reward-processing and logging hooks")
    if arguments.get("custom_convert_samples_to_train_data_path"):
        raise ValueError("A custom training-data converter could bypass the TCS cap contribution")
    if arguments.get("reward_key") != "reward":
        raise ValueError("TCS cap contribution requires the original rubric reward key")
    _validate_normalization(
        estimator=arguments.get("advantage_estimator"),
        center_rewards=not arguments.get("disable_rewards_normalization", False),
        standardize_quality=not arguments.get("disable_grpo_std_normalization", False),
        standardize_advantages=arguments.get("normalize_advantages", False),
    )


def _validate_samples(samples):
    question_keys, rollout_ids, caps = {}, set(), []
    for sample in samples:
        if sample.group_index is None:
            raise ValueError("TCS cap contribution requires explicit question group identities")
        question_key = (sample.metadata or {}).get("question_key")
        if not question_key or question_keys.setdefault(sample.group_index, question_key) != question_key:
            raise ValueError("TCS cap contribution requires one pinned question per group")
        rollout_id = sample.rollout_id if sample.rollout_id is not None else sample.index
        if rollout_id is None or rollout_id in rollout_ids:
            raise ValueError("TCS cap contribution supports one sample per rollout, with unique rollout identities")
        rollout_ids.add(rollout_id)
        status = getattr(sample.status, "value", sample.status)
        if status not in ("completed", "truncated"):
            raise ValueError("TCS cap contribution requires a completed or recorded capped answer")
        cap = int(status == "truncated")
        if not isinstance(sample.reward, dict):
            raise ValueError("TCS cap contribution requires the original rubric reward dictionary")
        recorded = sample.reward.get("generator_truncated", cap)
        if type(recorded) not in (bool, int, float) or recorded not in (0, 1) or recorded != cap:
            raise ValueError("Judge finish classification disagrees with the recorded sample status")
        caps.append(cap)
    return caps


def _components(args, samples):
    # Reuse the production normalization owner, including its group identity logic.
    from miles.ray.rollout.train_data_conversion import _normalize_rewards_by_rollout, _post_process_rewards

    if args.custom_reward_post_process_path != POST_PROCESS_PATH or args.custom_rollout_log_function_path != LOG_PATH:
        raise ValueError("TCS cap contribution requires both its reward-processing and logging hooks")
    _validate_normalization(
        estimator=args.advantage_estimator,
        center_rewards=args.rewards_normalization,
        standardize_quality=args.grpo_std_normalization,
        standardize_advantages=args.normalize_advantages,
    )
    if args.reward_key != "reward":
        raise ValueError("TCS cap contribution requires the original rubric reward key")
    caps = _validate_samples(samples)
    raw, quality = _post_process_rewards(args, samples, custom_reward_post_process_func=None)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 7
        for value in raw
    ):
        raise ValueError("TCS cap contribution requires finite seven-point rubric scores")
    # Change only a local copy. The cost uses the same groups but is never standardized.
    cap_args = copy.copy(args)
    cap_args.grpo_std_normalization = False
    centered_caps = _normalize_rewards_by_rollout(cap_args, samples, caps, prompt_group_sizes=None)
    details = [
        {
            "protocol": PROTOCOL,
            "coefficient": COEFFICIENT,
            "capped": cap,
            "quality_normalized": score / 7,
            "quality_advantage": advantage,
            "cap_cost": COEFFICIENT * cap,
            "cap_advantage": -COEFFICIENT * centered,
            "combined_advantage": advantage - COEFFICIENT * centered,
        }
        for score, advantage, cap, centered in zip(raw, quality, caps, centered_caps, strict=True)
    ]
    return raw, details


def post_process(args, samples):
    """Miles callback: preserve raw grades and return the combined learning weights."""
    raw, details = _components(args, samples)
    return raw, [row["combined_advantage"] for row in details]


def component_metrics(samples, details):
    if not details:
        return {}
    by_question = {}
    for sample, row in zip(samples, details, strict=True):
        by_question.setdefault(sample.group_index, []).append(row["quality_normalized"])
    prefix = "rollout/cap_penalty/"
    return {
        prefix + "coefficient": COEFFICIENT,
        prefix + "quality_normalized": statistics.mean(row["quality_normalized"] for row in details),
        prefix
        + "quality_within_group_variance": statistics.mean(
            statistics.pvariance(values) for values in by_question.values()
        ),
        prefix + "cap_fraction": statistics.mean(row["capped"] for row in details),
        prefix + "cap_cost_mean": statistics.mean(row["cap_cost"] for row in details),
        prefix + "quality_advantage_mean": statistics.mean(row["quality_advantage"] for row in details),
        prefix + "quality_advantage_std": statistics.pstdev(row["quality_advantage"] for row in details),
        prefix + "cap_advantage_mean": statistics.mean(row["cap_advantage"] for row in details),
        prefix + "cap_advantage_abs_mean": statistics.mean(abs(row["cap_advantage"]) for row in details),
        prefix + "cap_advantage_abs_max": max(abs(row["cap_advantage"]) for row in details),
        prefix + "combined_advantage_mean": statistics.mean(row["combined_advantage"] for row in details),
        prefix + "combined_advantage_std": statistics.pstdev(row["combined_advantage"] for row in details),
    }


def log_rollout(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    # Logging runs before train-data conversion. Use the same calculation in both callbacks.
    from miles.utils.metric_utils import compute_rollout_step
    from miles.utils.tracking_utils import tracking

    _, details = _components(args, samples)
    for sample, row in zip(samples, details, strict=True):
        sample.metadata = {**(sample.metadata or {}), METADATA_KEY: row}
    metrics = component_metrics(samples, details)
    metrics["rollout/step"] = compute_rollout_step(args, rollout_id)
    tracking.log(args, metrics, step_key="rollout/step")
    return export_rollout(rollout_id, args, samples, rollout_extra_metrics, rollout_time)
