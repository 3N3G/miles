"""Per-sample Miles hook for the VM-owned TCS rubric service."""

import hashlib
import json
import math
import os

from experiments.tcs_async_rl.group_inference import final_answer
from experiments.tcs_async_rl.rl_artifacts import save_generated_payload, save_judge_outcome

REWARD_PROTOCOL_VERSION = 4


def question_key(row):
    values = {name: row[name] for name in ("problem", "answer", "rubric")}
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prepare_smoke_row(row):
    return {
        "prompt": row["problem"],
        "answer": row["answer"],
        "metadata": {
            "question_key": question_key(row),
            "cohort": row["cohort"],
            "paper_id": row["paper_id"],
            "node_id": row["node_id"],
        },
    }


def validate_reward(result):
    value = result.get("reward")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 7
    ):
        raise ValueError("Rubric service returned an invalid seven-point reward")
    method = result.get("grading_method", "anonymous_pair")
    output = {"reward": float(value)}
    if method == "reference_guided":
        scores = result.get("scores")
        if (
            type(result.get("judge_presentations")) is not int
            or result["judge_presentations"] != 1
            or not isinstance(scores, list)
            or len(scores) != 1
            or type(scores[0]) not in (int, float)
            or scores[0] != value
            or "judge_order_gap" in result
        ):
            raise ValueError("Invalid single-reference presentation contract")
        output["judge_presentations"] = 1.0
    elif method == "anonymous_pair":
        gap = result.get("judge_order_gap")
        if isinstance(gap, bool) or not isinstance(gap, (int, float)) or not math.isfinite(gap) or not 0 <= gap <= 7:
            raise ValueError("Rubric service returned an invalid answer-order gap")
        output["judge_order_gap"] = float(gap)
    else:
        raise ValueError("Unknown grading method in reward response")
    if "generator_truncated" in result:
        if type(result["generator_truncated"]) is not bool:
            raise ValueError("Rubric service returned an invalid generator finish classification")
        output["generator_truncated"] = float(result["generator_truncated"])
    if "generator_completed" in result:
        if type(result["generator_completed"]) is not bool or (
            result["generator_completed"] and result.get("generator_truncated", False)
        ):
            raise ValueError("Rubric service returned an invalid model-stop classification")
        output["generator_completed"] = float(result["generator_completed"])
    return output


def scoring_request(sample):
    status = getattr(sample.status, "value", None)
    if status not in ("completed", "truncated"):
        raise ValueError("TCS grading requires a recorded model stop or token limit, not an inference failure")
    truncated = status == "truncated"
    candidate = final_answer(sample.response)
    if not sample.metadata.get("question_key"):
        raise ValueError("TCS reward requires a pinned question identity")
    return {
        "question_key": sample.metadata["question_key"],
        # Full thinking remains in the generated artifact. The judge consumes
        # only this exact extracted answer, including a recorded empty stop/cap.
        "final_answer": candidate or "",
        "generator_truncated": truncated,
        "generator_completed": status == "completed",
    }


def _request_body(sample, raw_generation):
    """Reuse the exact JSON written locally. Never round-trip long token arrays through disk."""
    fields = json.dumps(scoring_request(sample), ensure_ascii=False, allow_nan=False).encode()
    if raw_generation is None:
        return fields
    # Both fragments come from json.dumps. Only the short envelope needs encoding here.
    return b"".join((fields[:-1], b', "raw_generation": ', raw_generation, b"}"))


async def reward(args, sample, **kwargs):
    # aiohttp is a runtime dependency of Miles; keep the pure data helpers usable on the VM.
    import aiohttp

    generated_path, raw_generation = None, None
    if args.save_debug_rollout_data:
        generated_path, raw_generation = save_generated_payload(
            args.save_debug_rollout_data, sample.to_dict(), compress=os.environ.get("TCS_COMPRESS_ARTIFACTS") == "gzip"
        )
    try:
        if not args.rm_url:
            raise ValueError("TCS reward requires --rm-url")
        body = _request_body(sample, raw_generation)
        del raw_generation
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
            async with session.post(args.rm_url, data=body, headers={"Content-Type": "application/json"}) as response:
                if response.status != 200:
                    raise RuntimeError(f"TCS rubric service HTTP {response.status}; no zero reward substituted")
                result = validate_reward(await response.json())
    except Exception as error:
        save_judge_outcome(generated_path, error_type=type(error).__name__)
        raise
    save_judge_outcome(generated_path, result=result)
    return result
