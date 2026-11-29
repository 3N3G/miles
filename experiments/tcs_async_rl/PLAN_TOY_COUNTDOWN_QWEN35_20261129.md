# Qualify Qwen3.5-4B for Countdown

The3B model solves1/384 hard fresh questions and2/128 smaller-target questions. Its raw failures include wrong card counts, unavailable cards and malformed calls. Smaller targets alone did not establish a useful solve rate. Test the already cached Qwen3.5-4B with its native thinking mode before spending on long Countdown learning.

Use Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a and scripts/models/qwen3.5-4B.py. Start from original weights. Enable thinking. Disable MTP training and speculative decoding. Use one MI350 with the qualified colocated/offloaded layout. This is a model/prompt viability probe, not a controlled estimate of which individual change helps.

Take16 questions from each of the four bands in the existing fresh384-question development set, with selection seed20261129. All64 are solvable. No supplied evaluation file is used. Keep all2400 original fresh training rows as unused inputs for this inference-only job. Use two previously verified, disjoint positive demonstrations. Show tool calls without extra narrated planning. Let the model's native thinking format control reasoning.

The pinned Qwen3.5 template uses function/parameter XML, unlike Qwen2.5's JSON calls. Parse both native formats strictly. For thinking-enabled inputs, execute only the action after the closing think tag. Reject unfinished reasoning and duplicate parameters. Validate canonical tool append tokens and zero observation loss masks on the actual tokenizer before inference. The model receives no witnesses, bands or solution counts in its prompt.

## Preflight repair

Probe v1 failed before generating answers after37 seconds. Its synthetic assistant had empty reasoning. The template joined adjacent newlines into one tokenizer token, so it could not extend the generation prefix exactly. Keep the strict prefix guard. Use nonempty reasoning in both synthetic assistant controls. This changes no model input, reward, sampler or inference budget. The CPU tokenizer check with Transformers5.19.0 now verifies the prefix and canonical tool append, including alternate EOS. The actual GPU preflight still checks native bookkeeping and zero observation masks. Preserve v1 and submit v2 with identical data bytes and a fresh compiler cache namespace.

Give each turn8192 tokens, each trajectory16384 tokens, context32768 and at most40 tool calls. Input metadata owns the turn budget. GPU preflight requires every row to match the declared limit. The runtime must use that value, bounded by remaining trajectory tokens. Keep temperature1/full support and reward version4. No optimizer update or checkpoint is requested. Request at most30 minutes on one GPU within the original twelve-hour/eight-reservation limit. Use an isolated compiler cache and the existing qualified AITER cache.

Validate actual memory use, loaded model dimensions, initial weight transfer, generation limits and exact feedback/reward replay. Read every successful expression and fixed random failures. Report solves, caps, valid and repeated checks, tool errors and token counts. Archive failures and repair the same probe if infrastructure blocks it. A positive inference result qualifies a longer RL proposal within this exploration. It is not evidence of learning.
