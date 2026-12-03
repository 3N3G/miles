# Experiment: eight-answer groups with full sampling support

## TLDR

Prepare the user's new Qwen3.5-4B TCS run with8 answers per problem and32 problems per optimizer update.
Target global batch256. Disable top-k, set top-p1 and keep temperature1.
Use all20 easy and216 medium task variants from the first update. Do not add unmeasured hard questions.
Initialization and compute/judge budgets await the two recorded user choices. No new GPU job is authorized by this draft alone.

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

- Model: pinned Qwen3.5-4B revision`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, thinking enabled. Starting weights are pending: recommend the original weights rather than checkpoint136.
- Training data: the existing236-row bundle, SHA256`d4b0169b64874a4cfd2389fc57575fff9787ffe5d7f9d76ed03906dd75f23631`. It contains20 easy and216 medium variants from146 papers. Preserve natural row frequencies and shuffling. No reward-based selection.
- Concrete data example: the Reed–Muller IOP paper asks to prove that functions with pairwise agreement at mostδ admit at most`C/(C²−δ)` functions agreeing with a fixed function on fractionC, for`C>√δ`. The seed20261202 example was read with its actual thinking chat template. The actor receives the problem alone.
- Validation: the same pinned12 development questions,6 per difficulty, from12 papers. Use32 sampled answers per question before and after training,384 per screen. These questions are training-eligible. FOCS2026 and STOC2026 stay sealed.
- Sampling: training group8, global batch256,32 problem draws per update. Both screens use the new temperature1, top-p1 and top-k−1, with90000 output and98304 context tokens. Old truncated-support scores are not the new baseline.
- Optimization: retain asynchronous CISPO, learning rate1e-6, current optimizer, quality standardization and centered0.05 cap advantage. Preserve raw0–7 grades. No new entropy or KL penalty. Keep Torch/BF16 log probabilities, MTP and the existing trainer/rollout topology.
- Resource reasoning: two trainer GPUs use TP2, with six rollout GPUs in three TP2 engines. The98304-token dynamic microbatch limit stays fixed. Batch256 accumulates more microbatches rather than doubling a microbatch. Keep96 admitted samples:12 groups of8. The completed-group buffer can hold32 groups. Actual GPU memory and accumulation remain runtime checks.
- Resource guards: the draft reserves one hour for finishing a larger batch and saving. The previous batch128 run's maximum recorded train time was24.4 minutes. Linear batch scaling estimates48.8 minutes, which is not a measurement. Request an earlier save if observed timing needs it. For a new25USD ledger, stop training at20USD spent/reserved to leave5USD for the final screen.
- Judge: unchanged labeled-reference v5, GPT-6 Luna/high, original weighted Boolean rubrics and final-answer extraction. Preserve HTTP failures and bounded retries. Never substitute an infrastructure failure with zero. Spot-check raw judgments.
- Metrics: fixed-question mean score/7, raw score, full-credit fraction, caps, response length and empty finals. Training checks include normalized within-group reward variance, varied-group fraction, actual group/sample counts, quality/cap advantage scales, full-policy entropy, reference KL, trainer/rollout mismatch, effective sample size, clipping, gradient norm, microbatch count, staleness and actual three-engine weight publication.
- Controls: exact source/HF tensor comparison before baseline evaluation, zero optimizer updates in screens, unchanged inputs and grading between screens. Preserve the prior valid-reference, empty and irrelevant-answer judge controls. Check the first256-answer batch has32 correctly formed groups of8. Existing minimum-varied-group validation stays active without filtering questions.
- Seeds: training/sampling20261124. One training seed. Screen responses are sampled, not expected to match token-for-token.
- Statistical analysis: paired original-question means, separate easy/medium strata,10000 bootstrap draws, seed20261130. Report95% intervals conditional on these questions and sampling runs. This is not a seed-level test or held-out generalization claim.

## Allocation and budget choices

| Choice | Bounds |
|---|---|
| Recommended fresh budget | One12-hour training allocation, up to2 hours before and2 hours after,8 MI350 GPUs. Up to25USD in new judging, in addition to the closed prior ledger. |
| Existing remaining bounds | At most7h18m further allocation time plus2 hours of final screening. The baseline must fit the remaining main allowance. Existing25USD cumulative judge cap leaves9.4532027USD. |

Do not submit until the user chooses initialization and budget. A fresh ledger requires explicit fresh-budget selection.
Otherwise inherit the exact closed ledger. Valid identical-request judge caches may be reused without changing their old receipts.
Reserve enough judging budget for the final screen. Preserve source136 and all old checkpoints.

## Results

No new inference, optimizer update or judge call has occurred.
The [draft training configuration](rl_easy_medium_group8.proposed.json) and [draft before-screen configuration](checkpoint_screen_group8_before.proposed.json)
resolve on the CPU with the requested grouping and sampling flags. The [resource preflight](evidence/group8_resource_preflight_20261202.json)
records measured old values separately from estimates. Fifteen screen/comparison CPU tests and Ruff pass.
Real batch256 GPU memory and startup remain unverified.
The [preparation receipt](evidence/group8_preparation_archive_20261202.json) verifies the clean AMD source copy
and all11 preparation artifacts in the immutable private archive. No new GPU job was submitted.
Record each submission, first-batch validation, raw examples, actual consumed GPU time and exact final checkpoint here after execution.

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

1. Finalize the two user choices, freeze configurations and validate the baseline/launch paths.
2. Run and inspect the baseline, then train and supervise through final saving, archives and W&B verification.
3. Complete the matched final screen within the selected bounds and report the measured differences.

## Questions

The two pending research choices are recorded in[QUESTIONS.md](../../QUESTIONS.md).
Hard questions remain excluded. A separate hard-question pilot would need an explicit data decision.
