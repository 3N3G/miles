# Experiment: eight-answer groups with full sampling support

## TLDR

Prepare the user's new Qwen3.5-4B TCS run with8 answers per problem and32 problems per optimizer update.
Target global batch256. Disable top-k, set top-p1 and keep temperature1.
Use all20 easy and216 medium task variants from the first update. Do not add unmeasured hard questions.
Approved on December3: start from the original pinned weights, use a fresh compute budget, and leave judging uncapped.
The selected initial bounds are12 hours for RL plus up to2 hours per matched screen on8 MI350 GPUs.

## Background / motivation

The [preceding fixed-question comparison](RESULTS_EASY_MEDIUM_20261126.md) showed no score gain after28 saved mixed-difficulty updates.
That model had already received easy-only training. The newer cap attempt saved no new weights before its judge-request failure.
Its repaired replacement584201 was still queued when the user requested this different setup. It was canceled before allocation.
All earlier models, configurations and results remain preserved.

## Concrete question we are answering

Does the requested group8/full-support configuration improve fixed-question rubric scores within the selected budget?
Positive evidence means a higher before/after score under the same new inference settings, supported by raw proof checks.
No gain means this implementation and budget did not show improvement. It does not isolate the effect of any single change.
The first baseline screen and first optimizer batch are the earliest checks for missing reward variation or broken optimization.

## Methodology

- Model: pinned Qwen3.5-4B revision`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, thinking enabled. Starting weights are the original pretrained weights, as selected by the user on December3. No old model, optimizer or rollout state is restored.
- Training data: the existing236-row bundle, SHA256`d4b0169b64874a4cfd2389fc57575fff9787ffe5d7f9d76ed03906dd75f23631`. It contains20 easy and216 medium variants from146 papers. Preserve natural row frequencies and shuffling. No reward-based selection.
- Concrete data example: the Reed–Muller IOP paper asks to prove that functions with pairwise agreement at mostδ admit at most`C/(C²−δ)` functions agreeing with a fixed function on fractionC, for`C>√δ`. The seed20261202 example was read with its actual thinking chat template. The actor receives the problem alone.
- Validation: the same pinned12 development questions,6 per difficulty, from12 papers. Use32 sampled answers per question before and after training,384 per screen. These questions are training-eligible. FOCS2026 and STOC2026 stay sealed.
- Sampling: training group8, global batch256,32 problem draws per update. Both screens use the new temperature1, top-p1 and top-k−1, with90000 output and98304 context tokens. Old truncated-support scores are not the new baseline.
- Optimization: retain asynchronous CISPO, learning rate1e-6, current optimizer, quality standardization and centered0.05 cap advantage. Preserve raw0–7 grades. No new entropy or KL penalty. Keep Torch/BF16 log probabilities, MTP and the existing trainer/rollout topology.
- Resource reasoning: two trainer GPUs use TP2, with six rollout GPUs in three TP2 engines. The98304-token dynamic microbatch limit stays fixed. Batch256 accumulates more microbatches rather than doubling a microbatch. Keep96 admitted samples:12 groups of8. The completed-group buffer can hold32 groups. Actual GPU memory and accumulation remain runtime checks.
- Resource guards: the draft reserves one hour for finishing a larger batch and saving. The previous batch128 run's maximum recorded train time was24.4 minutes. Linear batch scaling estimates48.8 minutes, which is not a measurement. Request an earlier save if observed timing needs it. Judging has no dollar stop. Preserve the append-only reservations and settled-cost ledger through all three sequential phases.
- Judge: unchanged labeled-reference v5, GPT-6 Luna/high, original weighted Boolean rubrics and final-answer extraction. Preserve HTTP failures and bounded retries. Never substitute an infrastructure failure with zero. Spot-check raw judgments.
- Metrics: fixed-question mean score/7, raw score, full-credit fraction, caps, response length and empty finals. Training checks include normalized within-group reward variance, varied-group fraction, actual group/sample counts, quality/cap advantage scales, full-policy entropy, reference KL, trainer/rollout mismatch, effective sample size, clipping, gradient norm, microbatch count, staleness and actual three-engine weight publication.
- Controls: exact source/HF tensor comparison before baseline evaluation, zero optimizer updates in screens, unchanged inputs and grading between screens. Preserve the prior valid-reference, empty and irrelevant-answer judge controls. Check the first256-answer batch has32 correctly formed groups of8. Existing minimum-varied-group validation stays active without filtering questions.
- Seeds: training/sampling20261124. One training seed. Screen responses are sampled, not expected to match token-for-token.
- Statistical analysis: paired original-question means, separate easy/medium strata,10000 bootstrap draws, seed20261130. Report95% intervals conditional on these questions and sampling runs. This is not a seed-level test or held-out generalization claim.

## Approved allocation and accounting

The user selected original weights and stated on December3: “fresh budget of however much you want / need and yeah judging unlimited too”.
The [authorization record](evidence/group8_authorization_20261203.json) freezes that decision and the sole judge-config change: `usd_cap:25` to `null`.
Keep the grading model, effort, prompt, rubric, pricing and retries unchanged.
Use one12-hour RL allocation plus up to2 hours before and2 hours after, each on8 MI350 GPUs.
Training requests its final save one hour before walltime. Diagnostic repairs remain covered by the standing inference-repair permission.
The new ledger begins at zero. Do not inherit the superseded experiment's15.5467973USD ledger.
Close each scorer before transferring its exact new ledger to the next phase. Spending remains measured despite the removed cap.
Preserve source136 and all old checkpoints. Keep hard excluded.

## Results

The repaired original-weight baseline completed384/384 answers on AMD job586061, with zero optimizer updates.
All3 engines passed the original HF tensor comparison. The screen and receipt checks passed.
Easy mean reward is5.151/7 (121/192 full credit); medium is1.917/7 (34/192 full credit).
All6 medium questions have varied positive rewards. One early model stop with an empty final was actually graded and did not crash.
The full [baseline archive](https://huggingface.co/datasets/3N3G/internalization-runs/tree/a4a39fc45566f8411ceb0c4ddb7d483aa0404672/miles/easy-medium-group8-before-v2)
contains2720 hash-verified files,500007303 bytes. Allocation used39m36s on8 GPUs.
See the [raw-proof review and baseline evidence](evidence/group8_baseline_v2_20261203.json).
The narrow prompt candidate failed its fresh check. Keep the accepted v5 prompt under the [recorded comparison](GROUP8_JUDGE_FRESH_CHECK_20261203.md).
Training attempt586577 failed during argument validation, before loading a model or generating an answer.
The [parser repair](GROUP8_PARSER_REPAIR_20261203.md) passes42 focused tests and the full AMD native parser in diagnostic586768.
Use[rl_easy_medium_group8_v3.json](rl_easy_medium_group8_v3.json), preserving original weights and12 hours on8 MI350 GPUs.
Batch256 training memory remains a first-update runtime check. The failed used configuration stays preserved.

Training completed23 successful updates and5888 consumed answers. Actual checkpoint22 passed runtime acceptance under the approved walltime-save guard. The [terminal verification](evidence/group8_training_terminal_verification_20261204.json) records the complete immutable archive and finished23-point W&B history. The matched final evaluation completed384/384 answers with zero optimizer updates. Easy mean score changed5.151→5.563/7 and medium1.917→2.281/7. Full-credit answers stayed155/384. Caps fell27→6. The [standalone result](RESULTS_GROUP8_MATCHED_20261205.md) gives the frozen paired-question intervals, raw-proof checks and the partial-credit breakdown.

### Planned plots

- Before/after mean rubric score by difficulty, with paired-question95% intervals and one raw example per aggregate.
- Training raw return and score/7 versus optimizer update, labeled as changing-question training metrics.
- Normalized within-group variance and varied-group fraction versus update.
- Full-policy entropy, reference KL and trainer/rollout mismatch in separate plots.
- Cap fraction and response length in separate plots.
- Actual allocated GPU time for comparisons. Asynchronous rollout-delivery time is not generation throughput.

## Global takeaways

Not measured. The researcher owns interpretation. Any later agent interpretation must be labeled draft.

## Next steps

1. Freeze approved configurations and validate the baseline/launch paths.
2. Run and inspect the baseline, then train and supervise through final saving, archives and W&B verification.
3. Complete the matched final screen within the selected bounds and report the measured differences.

## Questions

The two research choices were answered on December3 and moved to the answered section of[QUESTIONS.md](../../QUESTIONS.md).
Hard questions remain excluded. A separate hard-question pilot would need an explicit data decision.
