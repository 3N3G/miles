"""User-selected online filter for eight-answer TCS groups.

Reject eight exact zeros or at least seven scores of five or above.
Keep all other groups, including constant partial-credit groups. This callback
does not change rewards, regenerate answers, or permanently remove a problem.
"""

import math

FILTER_PATH = "experiments.tcs_async_rl.medium_hard_filter.filter_group"


def group_decision(scores):
    if len(scores) != 8:
        raise ValueError("The selected TCS filter requires exactly eight answers")
    if any(type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 7 for score in scores):
        raise ValueError("Require eight real, finite rubric grades in0–7; errors are not zero grades")
    if all(score == 0 for score in scores):
        return False, "tcs_eight_exact_zeros"
    if sum(score >= 5 for score in scores) >= 7:
        return False, "tcs_seven_or_more_five_plus"
    return True, None


def filter_group(args, samples, **kwargs):
    # Native filter types import Torch. Keep pure predicate tests CPU-only.
    from miles.rollout.filter_hub.base_types import FilterOutput

    if args.n_samples_per_prompt != 8 or args.reward_key != "reward":
        raise ValueError("The selected TCS filter requires group8and the original reward key")
    if len(samples) != 8 or any(isinstance(sample, list) for sample in samples):
        raise ValueError("Require eight complete single-response rollouts, not a partial or nested group")
    groups = {sample.group_index for sample in samples}
    questions = {(sample.metadata or {}).get("question_key") for sample in samples}
    if len(groups) != 1 or None in groups or len(questions) != 1 or None in questions or "" in questions:
        raise ValueError("Group filtering requires one pinned question and one group identity")
    keep, reason = group_decision([sample.get_reward_value(args) for sample in samples])
    return FilterOutput(keep=keep, reason=reason)
