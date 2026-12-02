# Experiment: TCS continuation with a bounded cap contribution

## TLDR

Resume Qwen3.5-4B checkpoint 136 with the approved cap contribution.
The user approved the objective, requested implementation, then said, “Run it and watch it.”
Use the prior ceiling of 12 RL hours on eight AMD MI350 GPUs, with screening extra.
Carry the existing judge ledger forward. It contains $11.5243763 against the existing $25 total cap.
Do not reset that ledger or enlarge the paid-judge budget.

## Background / motivation

The previous continuation showed no matched-question score gain.
It capped 1,308 of 3,584 training answers.
The [approved objective](CAP_PENALTY_DECISION_20261130.md) adds a centered cap contribution after quality standardization.
The [implementation](CAP_PENALTY_IMPLEMENTATION_20261130.md) passed 78 CPU tests and replayed all saved training answers.

## Concrete question we are answering

Can this continuation reduce capped generations while preserving or improving fixed-question rubric scores?
If completion and quality improve, report both measured changes.
If only completion improves, report a stopping change without claiming better proofs.
If neither improves, preserve the failed test and audit examples before proposing another research change.
This single continuation has no parallel training control, so it cannot isolate the penalty's causal effect.

## Methodology

- Model: the existing Qwen3.5-4B checkpoint at iteration 136, including its optimizer, scheduler and rollout/data state.
  Preserve that checkpoint and every earlier checkpoint.
- Data: the same 236 rows, comprising 20 easy and 216 medium questions, from pinned TCS v3 revision
  `8e486f2d980d926fa5543efe7f1f2adf475ce3ea`.
  An easy example asks for a rooted-forest expected-cost bound under correlated sampling.
  A medium example asks for a comparison-sorting lower bound under a nonuniform input distribution.
  The actor sees the problem through the unchanged Qwen thinking template, without the reference or rubric.
  FOCS 2026 and STOC 2026 remain sealed, with zero reads.
- Objective: preserve raw rubric grades and existing question-wise quality standardization.
  Apply the approved centered cap term in advantage units. Do not standardize it afterward.
  Count actual recorded truncation, rather than infer caps from response length.
- Keep CISPO, GRPO advantages, LR `1e-6`, global batch 128, four questions ×32 answers, and dynamic token microbatches.
  Keep all other optimizer, loss-reduction, MTP, precision, support-replay and staleness settings unchanged.
- Keep thinking, temperature 1, top-p 0.95, top-k 20, 90,000 output tokens and a 98,304-token context.
  Keep seed 20261124 and restored rollout state. Existing pending answers receive the new term when consumed.
- Judge: unchanged GPT-6 Luna/high, labeled-reference prompt v5, original weighted Boolean rubric and final-only extraction.
  Preserve its accepted calibration limitations. Run fresh reference/empty/irrelevant controls before submission.
- Baseline: reuse the existing 384-answer checkpoint-136 screen on six easy and six medium questions.
  Its easy and medium mean scores are 5.760 and 1.969 out of seven.
  These training-eligible questions are a development measurement, not a sealed generalization test.
- Final measurement: repeat that same screen on the final saved checkpoint if a valid checkpoint and judge budget remain.
  Allow at most one additional two-hour, eight-GPU screening allocation, within the same $25 ledger.
  Preserve sampling, identities, judge and answer count. Do not select questions by this run's outcomes.
- Statistics: report paired question-level mean-score, full-credit and cap-rate changes.
  Use descriptive 95% paired question-bootstrap intervals, 10,000 resamples, seed 20261130.
  Report one training seed. Do not present evaluation answers as independent training seeds or claim significance.

## Execution and supervision

The fresh configuration is [rl_cap_penalty_236_v1.json](rl_cap_penalty_236_v1.json).
Freeze code and config before submission. Use a unique checkout and run directory.
The training allocation is at most 96 GPU-hours. The optional final screen adds at most 16 GPU-hours.
The judge guard requests a final save at $22 spent plus reserved, retaining the existing $25 hard cap.

Shared scratch initially has about 88.6 GB free. The full periodic-save peak requires 151.3 GB.
Use the existing single-final-checkpoint mode, requiring 90.7 GB including workspace reserves.
Reclaim only clean, inactive Git checkouts, closed Ray caches, and hash-verified pre-grade cache copies backed by immutable HF files.
Preserve consumed rollout traces, all checkpoint directories, judge receipts and metrics.
Monitor scratch and request an earlier final save if the storage guard crosses its limit.
A hard failure before the final save can lose new optimizer updates. Keep the source checkpoint intact.

Request the final save 45 minutes before walltime. Inspect native optimizer progress, finite metrics, published weights,
judge/tunnel health, VM space and monitor heartbeats continuously.
At least hourly, inspect entropy, divergence, gradient norms, clipping, effective sample size, token lengths,
cap rate, raw rubric variation, bounded cap components and sampled proofs with their actual judge decisions.
Check the first delivered GPU batch against independent arithmetic and verify the first W&B optimizer row.
Keep quality separate from termination behavior in every interpretation.

Supervise through scheduler termination, final checkpoint verification, immutable HF upload, W&B readback and helper closure.
Repair implementation or inference failures within the remaining bounds. Preserve every used configuration and failure record.
Do not silently extend compute, change research hyperparameters, switch graders or reset the spending ledger.

## Results

The first allocation completed14 updates, then failed after one judge-request error.
No new checkpoint was saved. The [standalone report](RESULTS_CAP_PENALTY_FIRST_ATTEMPT_20261202.md) covers that attempt.
The [bounded repair](CAP_INFERENCE_REPAIR_20261202.md) preserves the original cumulative limit.
Final matched-quality results remain pending.

### Planned figures

- Fixed-question rubric score and full-credit rate before and after, split by difficulty, with one raw example beside each aggregate.
- Cap rate and response tokens against optimizer updates and elapsed training time.
- Quality advantage, cap contribution and combined advantage separately.
- Entropy, reference/rollout divergence, gradient norm, clipping, effective sample size and weight age.

## Global takeaways

Reserved for the user. Lower cap rate alone does not establish improved mathematical reasoning.

## Next steps

1. Complete storage recovery, fresh judge controls and launch validation.
2. Submit the bounded allocation and supervise its optimizer updates and evidence pipeline.
3. Verify the final checkpoint, repeat the fixed screen within its bound, and report quality separately from completion.
