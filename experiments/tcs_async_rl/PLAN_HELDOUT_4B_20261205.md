# Experiment: original and trained 4B on held-out TCSBench2026

## TLDR

Evaluate original Qwen3.5-4B and actual checkpoint22 on all120 questions from the requested TCSBench2026 evaluation set. Generate eight answers per question per model,1920 total. Use the same frozen Luna/high v5 judge and full-support90k-token sampling in both arms. Perform zero optimizer updates. This is the first evaluation of these model conditions on this held-out set.

The user requested both evaluations: “Can we first evaluate the 4B initial model and final checkpoint on this eval dataset?” This authorizes opening the previously sealed set for evaluation. It does not authorize using it for subsequent prompt or model tuning. Implementation choices below preserve the existing inference and grading settings. Before submission, restore the existing five-GiB VM reserve. Automatic approval review requires explicit permission for the proposed old-cache eviction.

## Background / motivation

The [development screen](RESULTS_GROUP8_MATCHED_20261205.md) increased mean rubric credit from50.48% to56.03%, while full-credit counts stayed155/384. Its12questions could enter training. The separate9B benchmark screened120different, mostly hard questions. Its11.05% rubric credit cannot be compared directly with our development scores.

## Concrete question we are answering

Does the saved23-update policy earn more rubric credit than its original weights on these120held-out problems? A positive paired difference supports improvement on this fixed test under this judge. A zero or negative difference does not show generalization under this budget. Neither outcome measures training-seed variability or establishes a4B-versus9B ranking under identical grading.

The cheapest failure checks are CPU-only source, overlap, prompt-length and rubric validation. These passed before inference. Runtime checks must establish the actual original/restored weights and real grades, without substituting infrastructure errors with zero.

## Methodology

- **Models:** Original `Qwen/Qwen3.5-4B` revision`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, and checkpoint22 from the completed23-update group8 training run. Preserve that source read-only. Generate no intermediate checkpoints or optimizer updates.
- **Data:** All120rows of `ian-and-friends/TCSBench_2026_eval`, revision`7e457d1f7ecdba6f840e2b7171d15e229410142e`. The parquet SHA256 is`0e3e22824e2ee20a2cc134a58afbac3c369fe7d911006887f40f99d5bc9c4c89`. Each conference/category stratum has30questions: FOCS/STOC2026 × proof writing/strategy. There are83papers,119hard questions and one medium question. No difficulty or outcome filtering.
- **Concrete example:** The first question asks for a structured algorithmic proof for the next-to-shortest simple directed path, within`O(n^4 m^3 log n)`time. Its rubric assigns1point to the simplicity obstruction,2to reductions,2to the core structural claim/algorithm,1to correctness composition and1to runtime. The full thinking-template input, reference and rubric were read during preparation. The actor receives only the original problem. The judge receives that problem, its original reference and rubric, and only the candidate's extracted final answer.
- **Contamination check:** No question hashes or paper IDs overlap the actual236-row training bundle. This does not establish absence from pretraining. The saved9B selection scores are excluded from actor and judge inputs.
- **Sampling:** Eight answers per problem in each arm. Seed and rollout seed20261124, temperature1,top-p1,top-k−1, thinking enabled,90000maximum output tokens,98304context tokens. Maximum formatted prompt length is2518tokens. Keep special tokens for final-answer extraction. Eight samples match the9B screen's sample count, but its top-p0.95 and different judge remain comparison limits.
- **Grading:** Preserve `judge_reference_v5_uncapped_20261203.json`, GPT-6Luna/high and prompt SHA256`8a3f737f10d43655d2cf6b64b7990d3841b75b0d5f8b6ad88971a3c351610926`. All120actual rubrics total7, despite the card mentioning some8-point rubrics. Keep Boolean item decisions and original weights. Do not tune this prompt using test outcomes. Prior calibration matched34/40assistant-labeled totals, with no independent human calibration. Inspect raw near-threshold decisions and failures, without silently changing scores.
- **Controls:** Use actual HF equality checking for original weights and exact three-engine checksum matching for checkpoint22. Verify960distinct sample IDs and eight answers for every pinned question in each arm. Verify zero new optimizer updates and no checkpoint save. On eight questions, two per conference/category stratum selected with seed20261205, run reference, empty and irrelevant-answer service checks before generation. Preserve and inspect any failed control. It is a grading warning, not permission to tune against test answers.
- **Metric:** Primary mean normalized rubric credit, averaging the eight scores per question and then all120questions. Report raw score/7, full-credit answer rate, fraction of questions with any full-credit answer, mean best-of-eight rubric credit, zero-score fraction, cap fraction, empty-final fraction and output lengths. Distinguish best-of-eight credit from probability of a complete solution.
- **Baselines:** Original weights are the matched control. Zero and reference answers are service controls. Existing9B scores provide separately labeled context only, since its judge/prompt/sampling differ. Do not treat different models as a matched causal comparison.
- **Seeds and uncertainty:** One existing training seed and one generation seed per checkpoint. Eight stochastic responses per problem. No additional training is authorized. Primary95%interval uses10000paired paper-cluster bootstrap draws, stratified by conference, seed20261205. Each draw samples the original number of papers within each conference with replacement, retaining every question from each sampled paper. Compute the question-weighted after-minus-before score for each draw. This keeps paired checkpoints and repeated-paper questions together. It measures conditional evaluation uncertainty, not training-seed or judge uncertainty. Category/conference breakdowns are descriptive, pointwise and unadjusted. There is one primary contrast and no sequential significance stopping.
- **Compute:** Two bounded four-hour allocations, each on one qualified8×MI350node, at most64GPUhours combined. Preserve the prior two trainer GPUs and three TP2rollout engines to use the tested checkpoint loader. No training takes place. Previous384-answer screens took35–40minutes. Scaling only by answer count suggests90–100minutes, but harder questions may approach the90k cap. Four hours provides room for longer answers and model startup. This is a planning estimate, not measured runtime. The30-minute single-MI210development queue cannot host this qualified eight-GPU topology.
- **Judging cost:** Keep the existing uncapped, append-only accounting. With1920answers,8kjudge-output budgets alone correspond to about$7.87 at the frozen pricing, before inputs, controls and retries. A rough planning allowance is$10–20, not a price guarantee or spending cap. Credentials stay in the authorized VM client.
- **Queues and supervision:** AMD's qualified MI350eight-GPU queue was occupied during preparation. MI300changes hardware and has not been qualified for these exact screens. Record compatible capacity while queued. Use the existing deterministic supervisors, owned process receipts, startup and completion hooks to this thread, and two-hour deep reviews while active. No foreground queue spinning or duplicate submission. Preserve already-running unrelated jobs.
- **Storage and publication:** Keep the five-GiB VM startup guard, AMD storage guard and original checkpoint. Verify immutable hashes before evicting any VM cache copy. Archive both complete outputs, prompts, configuration, all judge receipts and raw samples to the private results dataset. Keep checkpoints off the VM and out of result uploads. Publish a separate W&B evaluation run in the user's `geney` team with explicit original/23-update coordinates, complete config and artifact links. Do not alter the completed training history.

## Results

Both zero-update evaluations completed with960graded answers each. Mean rubric credit increased4.52%to5.33%, paired paper-bootstrap95%interval for the change[+0.34,+1.30]percentage points. Both arms produced0/960full-credit answers. The [standalone report](RESULTS_HELDOUT_4B_20261205.md) documents raw proof errors, grading limits and immutable evidence. The method and used configurations remained frozen.

### Planned plots

- Normalized mean rubric credit before/after, overall and by proof category, with labeled95%paired paper-bootstrap intervals.
- Full-credit answer rates and questions with any full-credit answer, labeled separately.
- Complete0–7score distributions, overall and by proof category.
- Per-question normalized before/after means, with83paper identities available in the supporting table.
- Cap rates and generated token lengths in separate plots. Every count plot starts at zero.
- Seeded raw input/output and actual rubric decisions next to aggregate examples. Select examples using fixed seed20261205, not observed gains.

## Global takeaways

The measured comparison is complete. Interpretation belongs to the researcher. Judge error is outside the reported bootstrap interval.

## Next steps

Both immutable arm archives and the paired comparison are published. The separate W&B evaluation uses coordinates0and23. See the standalone report and operational receipt for final readback verification. The user deferred the design of another RL run.

## Questions

No new scientific choice is pending. The automatic review's VM cache-clearance requirement is recorded in`QUESTIONS.md`.
