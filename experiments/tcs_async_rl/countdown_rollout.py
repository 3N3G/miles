"""Multi-turn Countdown generation using native token/log-probability bookkeeping."""

import json
from copy import deepcopy

from experiments.tcs_async_rl.countdown_env import MAX_CALLS, REWARD_SETTINGS, CountdownEpisode, parse_call

MAX_TURN_TOKENS = 1024


def turn_token_budget(metadata):
    value = metadata.get("max_output_tokens_per_turn", MAX_TURN_TOKENS)
    if type(value) is not int or value <= 0:
        raise ValueError("Per-turn output budget must be a positive integer")
    return value


def evaluation_turn_seed(metadata, turn):
    value = metadata.get("evaluation_sampling_seed")
    if value is None:
        return None
    if type(value) is not int or not 0 <= value <= 2**63 - MAX_CALLS or not 0 <= turn < MAX_CALLS:
        raise ValueError("Invalid evaluation sampling seed or tool-turn index")
    return value + turn


def generation_limits(*, max_turn_tokens=MAX_TURN_TOKENS):
    value = turn_token_budget({"max_output_tokens_per_turn": max_turn_tokens})
    return {"max_tool_calls": MAX_CALLS, "max_output_tokens_per_turn": value,
            "trajectory_budget_counts_tool_observations": True}


def assistant_separator(tokenizer):
    messages = [{"role": "user", "content": "dummy"}, {"role": "assistant", "content": "dummy"}]
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
    last_end = max(index for index, token in enumerate(tokens) if token == tokenizer.eos_token_id)
    separator = tokens[last_end + 1:]
    if tokenizer.decode(separator) != "\n":
        raise ValueError("This Countdown adapter requires the pinned Qwen assistant boundary")
    return separator


def missing_separator(tokens, *, eos_token_id, separator, alternate_eos_token_ids=()):
    if tokens[-1] == eos_token_id:
        return separator
    if tokens[-len(separator)-1:] == [eos_token_id, *separator]:
        return []
    if tokens[-1] in alternate_eos_token_ids:
        # Preserve the emitted alternate EOS and its real log probability.
        # The forced canonical turn boundary belongs to the masked observation.
        return [eos_token_id, *separator]
    raise ValueError(f"Assistant stop differs from its canonical chat boundary: suffix={tokens[-8:]}, "
                     f"eos={eos_token_id}, alternate_eos={alternate_eos_token_ids}")


def validate_tool_tokenization(tokenizer, example):
    """Compare the real native append helper with a complete chat-template pass."""
    from miles.rollout.generate_utils.tool_call_utils import update_sample_with_tool_responses
    from miles.utils.chat_template_utils import apply_chat_template
    from miles.utils.types import Sample

    messages, tools = example["messages"], example["tools"]
    # Nonempty reasoning keeps the generated thinking prefix token-stable.
    # Empty reasoning merges its two adjacent newlines in Qwen3.5's tokenizer.
    call = {"role": "assistant", "content": "", "reasoning_content": "Check the expression.", "tool_calls": [
        {"id": "control", "type": "function", "function": {"name": "check", "arguments": {"expression": "2+3+4+5"}}}]}
    reply = {"role": "tool", "name": "check", "tool_call_id": "control", "content": "Wrong target. Try again."}
    encode = lambda value, generation: apply_chat_template(
        value, tokenizer=tokenizer, tools=tools, tokenize=True, add_generation_prompt=generation)
    prompt, assistant = encode(messages, True), encode(messages + [call], False)
    if assistant[:len(prompt)] != prompt:
        raise ValueError("Countdown assistant prefix differs from its initial prompt")
    separator = assistant_separator(tokenizer)
    if assistant[-len(separator)-1:] != [tokenizer.eos_token_id, *separator]:
        raise ValueError("Canonical assistant turn has an unexpected suffix")
    # SGLang's real stop ends at EOS, before the template's trailing newline.
    emitted = assistant[:-len(separator)]
    n = len(emitted) - len(prompt)
    sample = Sample(tokens=emitted, response=tokenizer.decode(emitted[len(prompt):]), response_length=n,
                    rollout_log_probs=[-1.0] * n, loss_mask=[1] * n)
    prefix = missing_separator(sample.tokens, eos_token_id=tokenizer.eos_token_id, separator=separator)
    update_sample_with_tool_responses(sample, [reply], tokenizer=tokenizer, prefix_token_ids=prefix)
    if sample.tokens != encode(messages + [call, reply], True):
        raise ValueError("Native tool append differs from canonical complete conversation tokenization")
    if sample.loss_mask[:n] != [1] * n or any(sample.loss_mask[n:]):
        raise ValueError("Tool observations have nonzero training loss")
    if len(sample.rollout_log_probs) != sample.response_length or len(sample.loss_mask) != sample.response_length:
        raise ValueError("Tool response token bookkeeping differs")
    alternate = tokenizer.pad_token_id
    content = "dummy" + tokenizer.decode([alternate])
    alternate_messages = messages + [{"role": "assistant", "content": content,
                                      "reasoning_content": "Check the expression."}]
    canonical = encode(alternate_messages, False)
    emitted = canonical[:-len(separator)-1]
    if emitted[-1] != alternate:
        raise ValueError("Alternate Qwen EOS was not preserved as assistant content")
    n_alternate = len(emitted) - len(prompt)
    other = Sample(tokens=emitted, response_length=n_alternate, response=tokenizer.decode(emitted[len(prompt):]),
                   rollout_log_probs=[-1.0]*n_alternate, loss_mask=[1]*n_alternate)
    forced = missing_separator(other.tokens, eos_token_id=tokenizer.eos_token_id, separator=separator,
                               alternate_eos_token_ids=(alternate,))
    update_sample_with_tool_responses(other, [reply], tokenizer=tokenizer, prefix_token_ids=forced)
    if other.tokens != encode(alternate_messages + [reply], True) or any(other.loss_mask[n_alternate:]):
        raise ValueError("Alternate EOS tool append differs from canonical masked tokenization")
    return {"passed": True, "assistant_tokens": n, "observation_tokens": sample.response_length - n,
            "canonical_full_conversation_equal": True, "observation_loss_mask_zero": True,
            "real_eos_stop_simulated": True, "forced_separator_tokens": prefix,
            "alternate_eos_preserved_and_masked_boundary_validated": True}


async def generate(input):
    # Distributed/runtime imports stay inside the GPU allocation.
    from miles.rollout.base_types import GenerateFnOutput
    from miles.rollout.generate_utils.generate_endpoint_utils import (
        compute_prompt_ids_from_sample, compute_request_payload, compute_routing_headers,
        update_sample_from_response,
    )
    from miles.rollout.generate_utils.tool_call_utils import tokenize_tool_responses, update_sample_with_tool_responses
    from miles.utils.http_utils import post
    from miles.utils.types import Sample

    args = input.args
    tokenizer = input.state.tokenizer
    sample = deepcopy(input.sample)
    assert not args.partial_rollout, "Countdown retries whole episodes"
    if sample.response_length:
        raise ValueError("Countdown requires a fresh sample, not a partial trajectory")
    metadata = sample.metadata
    max_turn_tokens = turn_token_budget(metadata)
    if metadata["reward_protocol"] != REWARD_SETTINGS["protocol"]:
        raise ValueError("Input reward protocol differs from the frozen environment")
    episode = CountdownEpisode(metadata["countdown_task"], allow_give_up=metadata["allow_give_up"])
    sample.tokens = compute_prompt_ids_from_sample(input.state, sample, tools=metadata["tools"])
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    trace = []
    separator = assistant_separator(tokenizer)
    response_budget = input.sampling_params.get("max_new_tokens", args.rollout_max_response_len)
    for turn in range(MAX_CALLS):
        remaining = response_budget - sample.response_length
        if remaining <= 0:
            sample.status = Sample.Status.TRUNCATED
            break
        sampling = {**input.sampling_params, "max_new_tokens": min(max_turn_tokens, remaining)}
        if input.evaluation and (seed := evaluation_turn_seed(metadata, turn)) is not None:
            sampling["sampling_seed"] = seed
        payload, halted = compute_request_payload(
            args, sample.tokens, sampling, evaluation=input.evaluation,
            kv_cache_namespace=sample.kv_cache_namespace)
        if payload is None:
            sample.status = halted
            break
        output = await post(url, payload, headers=compute_routing_headers(args, sample))
        await update_sample_from_response(args, sample, payload=payload, output=output, update_loss_mask=True)
        trace.append({"role": "assistant", "content": output["text"]})
        if sample.status == Sample.Status.ABORTED:
            return GenerateFnOutput(samples=sample)
        if output["meta_info"]["finish_reason"]["type"] == "length":
            sample.status = Sample.Status.TRUNCATED
            break
        try:
            name, arguments = parse_call(output["text"], thinking=metadata.get("thinking_enabled", False))
        except (ValueError, TypeError, json.JSONDecodeError):
            name, arguments = "invalid_call", {}
        feedback = episode.step(name, arguments)
        if episode.outcome is not None:
            sample.status = Sample.Status.COMPLETED
            break
        message = {"role": "tool", "name": name, "tool_call_id": f"turn{turn}", "content": feedback}
        prefix = missing_separator(sample.tokens, eos_token_id=tokenizer.eos_token_id, separator=separator,
                                   alternate_eos_token_ids=(tokenizer.pad_token_id,))
        observation = tokenize_tool_responses([message], tokenizer=input.state.tokenizer)
        appended = len(prefix) + len(observation)
        if (sample.response_length + appended > response_budget
                or len(sample.tokens) + appended > args.rollout_max_context_len):
            sample.status = Sample.Status.TRUNCATED
            break
        update_sample_with_tool_responses(sample, [message], tokenizer=input.state.tokenizer, prefix_token_ids=prefix)
        trace.append(message)
    sample.reward = episode.finish(capped=sample.status == Sample.Status.TRUNCATED)
    sample.metadata = {**metadata, "countdown_transcript": episode.transcript, "messages": trace,
                       "countdown_outcome": episode.outcome}
    if len(sample.loss_mask) != sample.response_length or len(sample.rollout_log_probs) != sample.response_length:
        raise ValueError("Tool observations and assistant tokens have misaligned training data")
    if not any(sample.loss_mask):
        raise ValueError("Countdown produced no trainable assistant tokens")
    return GenerateFnOutput(samples=sample)
