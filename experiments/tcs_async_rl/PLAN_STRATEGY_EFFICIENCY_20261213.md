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

### Conditional 24-hour training budget

The [December 19 instruction](../../QUESTIONS.md#answered-2026-12-19--conditional-extension-of-the-strategy-pilot) supersedes the previous training limit. The user authorized up to 24 total hours on eight MI350 GPUs while progress continues. Charge actual Slurm allocation time including startup, shutdown and the failed attempt. Exclude queue time and the two completed screens. Keep the submitted job and its save deadline unchanged. If it uses all 496 minutes, 720 whole minutes remain. Otherwise compute the balance from actual elapsed seconds, rounding down. Check Slurm accounting before any extension.

**How I will monitor progress.** Use the [read-only check](strategy_progress.py) during the existing two-hour reviews and after finalization. The checks are operational judgments, chosen after the first two training passes. They cannot establish transfer. The [interrupted run](evidence/strategy_progress_start_20261219.json) has only two complete passes.

- Use all eight raw scores before filtering, including rejected groups. Track the same 151 hard questions every pass. Show the 23 medium questions separately. Count complete shuffled passes only. Skip partial passes at interruptions. Never fill a missing grade with zero.
- Compare the last two full passes with the two preceding full passes. Require the last two from the current allocation. Compare each question with itself, averaging 16 answers on each side. Give each hard question equal weight. Track raw mean and the fraction reaching at least 2/7. The second check guards against gains entirely from first points.
- Treat both measures rising, with at least one gain exceeding one paired standard error, as a reason to inspect the proofs for continued progress. Cluster the error estimate by paper. This is a noise check. Overlapping windows and repeated looks preclude a confirmatory interpretation.
- When neither increase clears that check at two successive pass endings, inspect for scoring, sampling or logging failures. If the plateau holds, request a synchronized early save through the [owned save helper](request_resource_save.py). Record the decision and verify the checkpoint. Rechecking the same pass does not count twice. Otherwise continue the current allocation under its guard. Mixed or insufficient evidence at its end does not trigger a new allocation.
- Before extending, check actual graded steps for genuine mathematical credit. Inspect caps, length, repetition, high scores and the historical and fresh subsets. Reject apparent gains explained by scoring errors or artifacts. Keep the periodic optimizer, publication, memory, service and archive checks.

**Conditional next allocation.** Only after progress, runtime acceptance, scorer drain, W&B reconciliation and full restores of original weights then results may the owner continue once. Confirm the actual tracker and final publication. Check prior submissions, queue forecasts, storage and the six controls again. Record the exact continuation configuration and available whole minutes before submitting. Keep the original two-hour save reserve. Do not allocate a job if the remaining time cannot cover startup, a training cycle and a safe save.

Use the same checkpoint lineage, optimizer, asynchronous state, data, filter, judge, rewards, budgets per answer and seed. Preserve all checkpoints. The 64 validation papers and FOCS/STOC 2026 stay excluded. Do not rerun a screen or change the earlier paired endpoint. Inspect progress in the last allocation under the same rule, then stop. No further continuation.

### December 19 continuation result

The [continuation](STRATEGY_RESUME_20261219.md) restored iteration 14. It exported rollout 15 but failed during reference scoring before an optimizer update. No new checkpoint exists. The [terminal audit](evidence/strategy_resume_terminal_20261219.json) verified the original grades for all 104 buffered answers and linked all 84 new generations to restored grades. The 24 new answers selected for the batch were distinct from the buffered answers.

The two training attempts used 3 hours 57 minutes 13 seconds of allocation time. No new complete pass qualified for the progress check. Runtime acceptance failed. The continuation rule therefore stopped here. No replacement, additional training or evaluation ran. The pending diagnostic would replay the exported batch with finer trainer memory measurements, subject to a separate GPU decision.

### December 19 supervised repair

The researcher [authorized](../../QUESTIONS.md#answered-2026-12-19--repair-and-supervise-the-failed-strategy-continuation) active recovery after the continuation failed before its first update. This supersedes the stop on that failure. The same progress rule and cumulative 24-hour limit apply. The two failed jobs used 13,438 and 795 seconds. They leave 1,202 whole minutes. AMD rejected a 20-hour 2-minute test request and accepted a 12-hour test request. Only mi3508x fits the qualified eight-GPU configuration. The [repair](rl_strategy_bedrock_v3.json) requests 12 hours, with a save request at 10 hours or sooner for a confirmed plateau or storage limit.

The reference pass exhausted GPU resources. The asynchronous error identifies no unique initiating operation. The [packing replay](evidence/strategy_repair_replay_20261219.json) used the actual lengths of all 16 exported batches. The failed batch keeps 5,900,362 tokens in 95 microbatches versus 62. The packing target drops from 98,304 to 65,536 tokens. Longer answers run individually. Their lengths, the 90,000-token response limit and the 128-answer optimizer batch stay intact. This CPU replay checks packing only.

Use the existing tiled output layer with 512 rows per tile. Retain BF16 projection and FP32 statistics. The earlier run used the same true and padded vocabulary size of 248,320. Per rank, one BF16 logit tensor falls from up to 22.73 GiB to 121.25 MiB. This excludes activations and optimizer state. Rounding and accumulation order can change. Require the two-GPU sequence-parallel score, gradient, entropy and multi-token prediction tests inside the allocation before training. Sample local video memory every two seconds. Check the first new optimizer ID 15, finite gradients, mismatch, entropy, all three changed-weight publications and W&B.

Use iteration 14 from the first job with its optimizer, scheduler, random state and asynchronous buffers. Check carried answers against original grades. Preserve all checkpoints, the 174 strategy questions, 64 excluded validation papers, FOCS/STOC 2026 exclusion, prompt, sampling, judge, filter, seed and reward. No new screen or benchmark evaluation.

Bound VM staging for this streamed archive only. The earlier run left about 181 MiB plus 206 MiB of verified duplicates already evicted after 13,438 seconds. Allow 1,280 MiB for 12 hours of similar growth above a 1,536 MiB live save threshold. Keep the 1 GiB transfer floor, incremental archives and full restore checks. The guard checks free space every 30 seconds during training. The ordinary 5 GiB startup rule stays in place elsewhere. Check actual growth at allocation and each review.

Use the existing quiet allocation, first publication, completion and supervisor exit hooks. Arm deep two-hour reviews on allocation. Compare full prefilter passes with strategy_progress across attempts. Verify proof quality and the earlier plateau rule. Include all wall time from every attempt. On failure diagnose, validate and record the repair before retrying sequentially from verified state within the remaining minutes. Verify actual checkpoint, scorer drain, W&B, and cloud restores of original weights before results. A successful allocation can continue only under the existing progress and verification gates. Stop on plateau, insufficient time for safe recovery or exhausted budget.

The [health observer](strategy_health.py) reads existing local heartbeats once per minute. It wakes the owner for a stale supervisor, guard or tunnel, low disk, a missing startup notification or an hour without optimizer progress during training. It makes no scheduler calls and never submits a job. An alert requests diagnosis. Only the prefilter analysis and proof checks can establish the operational plateau condition.

### December 20 supervised repair result

The [resumed training run](STRATEGY_REPAIR_20261220.md) restored iteration 14 and added 36 optimizer updates. All three engines agreed through iteration 50. The [final audit](evidence/strategy_repair_closure_20261220.json) confirms runtime acceptance, scorer drain, all 3,786 W&B values and full restores of the original 15 checkpoint files followed by 25,136 results files. The save guard ended training as planned.

The latest comparison used complete training passes 1 and 3 against 4 and 5, numbered from zero. It skipped the interrupted pass. The mean hard score rose by 0.116 of seven points. The fraction reaching two rose by 3.73 percentage points. Both increases exceed their paired standard errors. [Sampled answers and sensitivity checks](STRATEGY_REPAIR_DETAILS_20261220.md) support some genuine partial credit. Longer answers, more truncation, grading errors and the concentration of gains on previously successful questions limit this evidence. The progress rule allows one more allocation. No new validation or test result exists.

### December 20 final conditional allocation

All training attempts count. The scheduler charged 13,438 seconds for the first pilot, 795 for the failed continuation and 36,244 for the successful repair. That leaves 35,923 seconds from 86,400. The [final configuration](rl_strategy_bedrock_v4.json) requests 598 whole minutes on the same eight MI350 GPUs. Request a synchronized save after 478 minutes at most. Keep the two-hour reserve and the earlier plateau and resource stops. Queue time consumes no training allocation.

Restore the verified iteration 50, optimizer, scheduler, random state and asynchronous buffers. Require the parity check, the actual source digest on each engine and first new optimizer ID 51. Verify any carried examples against their original grades. Exclude the first 51 updates from new metrics. Keep the exact recipe and panel exclusions. Check the full chronological prefilter scans across attempts every two hours under the existing rule. Close the run after the last allocation. No new validation screen, test or further extension.

Before submitting, check all prior receipts, current scheduler state, available space and queue forecasts. Verify the source inventory, frozen input and six live controls again. The [preflight](evidence/strategy_extension_preflight_20261220.json) found 77.46 GB free on AMD against 90.70 GB required. The [storage observer](strategy_storage_wake.py) can notify the original owner on recovery. It submits no jobs. The [cleanup decision](../../QUESTIONS.md#2026-12-20--amd-rollout-copies-for-the-last-strategy-allocation) covers the verified batch copies only.

The [Flame backup and readback](evidence/strategy_rollout_archive_20261220.json) verified 4,020 pairs of batch files. Every restored size and SHA256 digest matched the CPU inventory. At verification all AMD originals were in place and the storage check still failed. The six live controls remain due before submission. No additional GPU time was used.

### December 20 storage recovery and launch

The [cleanup receipt](evidence/strategy_rollout_cleanup_20261220.json) records the removal of 8,040 backed-up AMD batch files and their staging links. Every source hash matched the Flame readback. The same 2,048 protected entries remained. The cleanup released 29.89 GB. AMD reported 107.42 GB free at submission, above the 90.70 GB requirement.

The [launch checks](evidence/strategy_extension_launch_20261220.json) confirmed the 15 source files, input identity and exclusions. Both reference answers scored 7/7. Both empty and both irrelevant answers scored 0/7. The [registry](jobs.jsonl) records the 12 restored control archives. Job 621589 queued for 598 minutes. The supervisor, guard, scorer, tunnel and notification checks passed. Start the two-hour reviews from allocation. A queued job provides no new training result.

### December 20 recovery from an interrupted grading connection

[AMD 621589 failed](evidence/strategy_transport_interruption_20261220.json) when the grading connection reset. It restored iteration 50 and published updates 51–54. The failure save wrote iteration 54. Runtime acceptance remains false. W&B closed as failed with all 415 values verified. All 512 training answers matched prior or current grades, including 128 carried into update 51.

The terminal scan found 748 generated answers. It matched 647 native successes and 38 lost outcomes to original cloud grades. The other 63 have a separate raw archive and no score. No failed request entered training or the eight accepted groups buffered in the checkpoint. In-flight positions may regenerate on resume. Match complete answer identities and keep all attempts separate. Exclude incomplete passes. This attempt completed no new pass and triggered no new plateau decision.

The [repaired client](reward_hook.py) resends the same bytes only on connection or payload transport failure. The original 1,800-second deadline covers all attempts. The delay starts at one second and reaches 15 seconds with up to two seconds of jitter. HTTP errors, invalid grades and exhausted retries still fail the run. The scorer reuses its original grade and archive tasks. A local HTTP server dropped a completed reply. The retry produced two identical requests, one judge call and one pair of receipts. The [SSH tunnel](reward_tunnel.py) now uses a private login connection. The archive helper also isolates AMD transfers and can reconnect at an exact byte offset. Two failed streams received no verified weights receipt. Require the complete original restore before accepting the results archive.

The [conditional retry](rl_strategy_bedrock_v5.json) covers the unused part of the same allocation under the supervised repair amendment. All four attempts used 54,620 seconds. The remaining 31,780 seconds allow 529 whole minutes. Request the save after 409 minutes at most. Keep the existing earlier stops and two-hour margin. This is a repair of the failed allocation. There is no further extension after success.

Before submission verify the 15 original checkpoint files, tracker 54, all three asynchronous state hashes, scorer drain, W&B closure, original weights restore and subsequent results restore. Preserve the failed state. Recheck the queue, duplicate submissions, both storage reserves, panel exclusions, pinned inputs and six live controls. Use the original optimizer, scheduler, random state, group filter and training settings. Recheck parity, all three engines and first new ID 55. Keep the same progress and proof checks every two hours. Do not start a new screen or benchmark. No AMD checkpoint removal is authorized by this plan.

### December 20 verified retry from iteration 54

The [interrupted training report](STRATEGY_INTERRUPTION_20261220.md) covers the four new updates and two proof checks. The [failure audit](evidence/strategy_transport_closure_20261220.json) confirmed all 15 original checkpoint files and all 3,427 results files. The scorer drained. All 415 training values matched the failed W&B run. None of the 38 grades recovered from Flame entered an optimizer update. The four updates covered 64 different questions. No new full pass or matched evaluation was available.

After the [approved checkpoint 7 cleanup](evidence/checkpoint7_eviction_20261220.json), shared space varied between 44.63 and 105.48 GB. The [launch check](evidence/strategy_transport_launch_20261220.json) measured 105.38 GB. Checkpoint 14 remains intact. Both reference controls scored 7/7. Both empty and both irrelevant controls scored 0/7. All 12 raw and graded control archives passed full restore.

AMD job 622045 queued for 529 minutes. The supervisor and notification tests passed. Its first expected update is 55. Check the eight buffered groups against their 64 original grades. Keep the 28 groups in flight separate. Start two-hour reviews when the allocation begins.

### December 22 interruption before the first new grade

[Job 622045](evidence/strategy_auth_interruption_20261222.json) failed after 464 seconds. It passed the two-GPU parity test and restored iteration 54. All three engines matched the parent twice. All 64 buffered answers matched their original grades. No optimizer update, new publication, W&B point or checkpoint followed. The scorer drained. The supervisor finished and runtime acceptance failed. The separate verification read all 16 pinned archives, including 499 results files.

The six controls passed before the 29-hour wait. Bedrock returned HTTP 401 on the first new answer and again on a reference with a fresh scorer. The specific cause remains unknown. The only saved generation reused position 9607 with a different answer. It has 15,938 response tokens. The earlier 29,155-token answer scored 7/7. Keep the new answer ungraded. No complete pass or progress comparison was added.

The [scorer repair](reward_service.py) loads the current Bedrock credential for each new grade. Repeated requests still reuse completed grades. Missing access still fails closed. Tests used a simulated rotation and a missing credential. Live access remains unverified after the change. The [storage check](evidence/strategy_transport_storage_20261222.json) covers the earlier VM archive. At final review AMD had 104.74 GB free and the VM had 2.28 GB. The VM needs 2.95 GB.

The [unsubmitted retry](rl_strategy_bedrock_v6.json) charges all five attempts. They used 55,084 seconds of 86,400. The remaining 31,316 seconds allow 521 whole minutes. Request the synchronized save within 401 minutes. Keep the two-hour reserve and earlier resource and plateau stops. Restore iteration 54 from job 621589. Require optimizer ID 55 first. Preserve the original optimizer, scheduler, asynchronous state, judge, data, group filter, validation papers and 2026 FOCS/STOC exclusion.

Before submission, confirm renewed Bedrock access with all six fresh controls. Verify both storage reserves, source files, input hashes, exclusions, prior submissions and live queues. Recheck the reference if the queue wait is long. Follow the existing two-hour review and final archive checks. Stop after a successful save. No extra evaluation or extension.
