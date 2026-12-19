# Approved pilot for faster 4B proof-strategy training

**Selected December 13.** Can 12 hours of strategy-only training raise rubric scores on hard questions from other papers? The [historical audit](STRATEGY_EFFICIENCY_20261213.md) found sparse high scores and long waits for useful groups. This pilot tests the combined recipe. It cannot isolate which change helped.

## How this connects to the full benchmark

The benchmark averages 60 strategy and 60 writing questions. A two percentage point gain on strategy adds one point overall if writing holds. Equal damage to writing cancels the gain. The goal here is to test the first link, transfer to new hard strategy questions. A training example can earn a point for identifying the obstacle while leaving the central lemma open. Check the [preselected central items](evidence/strategy_panels_20261213.json) alongside the scores.

The 16 training questions measure fitting. Check which actually reached the optimizer. The 64 other papers measure transfer within strategy. Neither measures writing. If validation and central arguments improve, the next decision is whether to check both skills on independent development papers. If only fitting improves, investigate overlap and overspecialization before considering more training. Stop after the matched strategy screen. Further training and benchmark evaluation need separate decisions.

## Method

Start from the original Qwen3.5-4B weights. Inherit the [prior recipe](rl_medium_hard_group8_v1.json), including asynchronous CISPO, learning rate 1e-6 and eight fresh answers per draw. Keep thinking, temperature 1, top-p 1, unrestricted top-k and 90,000 output tokens. Of 2,743 prior hard strategy answers, 1,939 exceeded 32,768 tokens. A simple shorter cap risks losing their finals.

Use [the previewed question sets and runtime overrides](evidence/strategy_efficiency_20261213.json). Their [selector](strategy_efficiency.py) reads only eligible TCS v3 bundles. Exclude all FOCS and STOC 2026 rows.

- Shuffle 174 strategy questions from 159 papers. Include 64 hard and 23 medium questions whose prior retained groups had different scores and reached at least 2/7. Add 87 randomly drawn hard questions unseen in the last run. These are input frequencies. The online filter changes the consumed mix. For example, the training pool includes the derivative construction and a fresh moment-matching problem.
- Reuse no old answers. Keep raw 0–7 rewards and the 0.05 centered cap adjustment. Reject eight zeros or at least seven scores of 5 or higher, then advance without retries.
- Use 16 retained questions per update, batch 128. Increase training concurrency from 96 to 168. Limit each of three engines to 56 running requests. At 98,304 tokens each, 56 requests need 5,505,024 token slots. The previous engine reported 5,732,351. Check actual cache size, retractions, GPU memory, lag and queue buildup. Slot arithmetic cannot guarantee fit.
- Use the same labeled-reference Luna/high v5 judge with its known limitations. Its prior assistant audit matched 34/40 totals. Record new scope acceptance before launch. Preserve the original prompts and controls. Reject provider failures. Inspect any reference score below 7 and require zero on empty and irrelevant controls.

## Measurement and decisions

Before and after training, generate eight answers each on the same 64 hard strategies from 64 distinct papers. Each paper is outside the prior 236-question pool, the 738 sampled question visits and the proposed training set. One example asks about alphabet size for list decoding. Also use 16 hard training questions drawn once without replacement with seed 20261214 to measure fitting. Both screens use identical inference, no filtering and zero updates. Verify original weights and the actual final saved iteration.

The sole primary endpoint is the paired mean raw score change on the 64 validation papers. Use 10,000 paired paper bootstrap draws and a two-sided 95% interval, seed 20261213. Evaluate once. Record 5+ and 7/7 rates, caps, length, scores on completed answers and fit-panel change descriptively. Before generation, identify the central construction or lemma from each validation rubric. Blind an independent review to condition and score on one seed-selected pair from each of 16 validation papers. Check central claims, including asymptotic bounds. Compare the paired answers in both orders. No grade changes. This is a limited check on [rubric exploitation](https://arxiv.org/abs/2605.12474).

A positive lower bound supports higher validation reward for this seed. Claim stronger strategy only with supporting proof checks. If fitting rises alone, examine transfer. If both stay flat, inspect the best failed constructions before considering worked examples or hints. Do not tune on the benchmark test. One exploratory training seed, 20261124, preserves the old starting conditions. Use generation seed 20261213 in both screens. Confirm a promising result separately with at least three training seeds before generalizing. Those extra runs are outside this request.

## Resource and monitoring plan

Use one AMD node with eight MI350 GPUs for up to 12 training hours, plus two hours per screen. Maximum 128 GPU-hours. Keep the two-hour training save reserve. Compare compatible queues and check available storage first. Preserve all existing checkpoints.

At 8,297 historical response tokens per second and 48.4% retention, the model projects 24–31 steady minutes per update with half to full overlap. This assumes 45,113 tokens per answer and linear trainer scaling. It gives no speed credit for extra concurrency. Longer answers, stalls and startup can worsen this. Historical ledger cost was $7.81. At unchanged per-call cost, 8,000–12,000 calls would cost about $11–16. This is an estimate under the prior uncapped accounting policy.

Log updates and varied hard strategy groups consumed per GPU-hour. The previous rate was 150/80.74, or 1.86 groups per GPU-hour. Aim for at least twice that rate. Also track varied hard groups reaching 2+, their distinct questions, and the useful fraction of generated tokens. Repeated training on a small pool can inflate the count. Keep native metrics, W&B axes, the first-update audit, continuous supervision and two-hour reviews.

Plot paired validation changes by paper with the overall interval, then fitting changes separately. Plot cumulative varied hard groups against GPU-hours for both recipes. Show caps, length, staleness, entropy, policy divergence and gradient norms against actual updates. Attach a seeded proof pair to each comparison.

Preserve each run's original configuration, prompts and grading decisions. Archive raw generations before grading, then link grades by ID. Restore-check the original final checkpoint before results export. Record all generation-pinned Flame receipts in the job registry. Protect every checkpoint. See [storage and launch decisions](../../QUESTIONS.md).

## Frozen inputs

Use the [original-weight screen](checkpoint_screen_strategy_before_v1.json), [training configuration](rl_strategy_v1.json) and [input builder](strategy_pilot.py). The 16 fit questions and 64 validation questions use the same sampling parameters. Both screens use 56 concurrent requests per engine. Four fixed control questions cover both panels. Two are from the training pool. Choose the final source only from its actual restored checkpoint.

## Results

The input checks passed. The first reference control returned HTTP 429 on six attempts, including a delayed diagnostic. No GPU submission, generated answers, valid grades or optimizer updates. See [preflight evidence](evidence/strategy_preflight_20261213.json).

December 18 update. The [Bedrock route](evidence/strategy_bedrock_transition_20261217.json) passed all 12 controls. The [original-weight baseline](STRATEGY_BASELINE_20261218.md) finished with 640 graded answers and zero optimizer updates. [Verification and storage checks](evidence/strategy_before_20261218.json) cover both the completed evaluation and the staged training inputs. Training and the paired test remain pending.

### December 18 amendment for the interrupted pilot

The [training audit](evidence/strategy_terminal_20261219.json) verified 15 completed updates and a synchronized failure save at iteration 14. A grade archive preflight rejected ordinary mathematical prose. The job failed after 3 hours 43 minutes and 58 seconds. Runtime acceptance remains false.

The [researcher decision](../../QUESTIONS.md#answered-2026-12-18--evaluate-the-strategy-checkpoint-saved-after-an-interrupted-run) permits the [single matched final screen](checkpoint_screen_strategy_after_bedrock_v1.json) on this checkpoint. First verify the original weights and results archives by full restore, scorer drain and W&B closure. Compare with the completed original-weight baseline. Keep all 80 questions, including the one fitting question that did not reach training. Report actual exposure separately. The primary endpoint, proof checks and sampling plan above remain unchanged. This measures the shorter exposure only. No new training or benchmark evaluation is authorized.

### December 19 verification

The [training report](STRATEGY_TRAINING_20261219.md) covers the interrupted exposure only. The pilot used 193 varied hard strategy groups in 29.86 GPU-hours. These groups covered 114 distinct questions. The [archive checks](evidence/strategy_finalization_20261219.json) verified iteration 14 and the results by full readback. All 1,606 logged values matched the 15 native optimizer updates.

The operational repair keeps the generic CLI help file local for both archive paths. At the evaluation gate, a retry may increase the elapsed time since the scorer ledger last changed. Every other W&B field and the archived file hash must still match. The screen configuration, model, questions, sampling, judge and analysis stayed fixed.

### Matched comparison after 15 updates

The [paired report](STRATEGY_COMPARISON_20261219.md) covers the approved interruption checkpoint. The 64 validation papers gained 0.043 points out of 7. The 95% paired interval was −0.002 to +0.086. The preselected central items earned credit in three original answers and two trained answers out of 512 each. The separate 16 fitting questions gained 0.156 points. See [examples and limits](STRATEGY_COMPARISON_DETAILS_20261219.md). The study stopped here. No new training, proof-writing screen or benchmark retest ran.

### December 19 continuation amendment

After the matched comparison, the researcher requested resumption. The earlier failure and its comparison stay recorded. The [continuation](rl_strategy_bedrock_v2.json) uses the remaining 496 whole minutes of the original 12 training hours. Request the final save after 376 minutes. Keep the two-hour reserve. One eight-GPU MI350 allocation leaves two seconds unused.

Load iteration 14 read-only. Restore the optimizer, scheduler, random state, data cursor and asynchronous buffers. The first new update has ID 15. Retain the original absolute ceiling of 10,000 updates. Start separate logs, archives and checkpoints. Check carried groups against the original generation records. Keep the same 174 questions, exclusions, seed, group filter, reward, batch size, controls and judge. The archive scanner fix passed on the unchanged grade before the matched screen.

Measure continued exposure and throughput with the original diagnostics. Training returns cannot establish transfer. The completed validation comparison remains specific to 15 updates. This amendment adds no evaluation or statistical test.

The [first-credit audit](STRATEGY_FIRST_CREDIT_20261219.md) revisits the completed 15-update comparison only. The [continuation checks](evidence/strategy_continuation_queue_20261219.json) cover the source inventory, scorer controls, storage, queue and supervision before allocation.
