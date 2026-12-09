# Experiment: medium/hard TCS RL with online eight-answer filtering

## TLDR

The user requested launching Qwen3.5-4B RL on216medium and2283hard training questions. Generate8answers per problem. Reject a group when every score is exactly0, or at least7answers score5or more. Keep every other group and its original0–7rewards. Draw a fresh problem after rejection. Do not retry, binarize rewards, add a zero-variance filter, or permanently remove the problem. The score rule and fresh-problem policy are selected. The user explicitly authorized submission on December8 after storage cleanup. Submit the selected12-hour training allocation. The optional development panel remains frozen and unselected and does not block this training submission.

## Background / motivation

The previous23-update easy/medium run had a small held-out partial-credit gain, concentrated in writing, with no full-credit answers. The [research review](MEDIUM_HARD_RESEARCH_20261205.md) distinguishes sparse full proofs from useful partial-credit variation. The user chose broader medium/hard exposure and online sampling selection. This experiment changes data and selection together, so it cannot isolate either effect.

## Concrete question we are answering

Does the selected medium/hard training recipe improve proof-strategy rubric credit under a fixed before/after development screen within12training hours? A positive change supports improvement on this fixed panel under the frozen judge. It does not establish held-out generalization or prove that filtering caused the gain. No change would rule out this implementation and budget, not all medium/hard RL.

The cheapest failure checks are the exact filter boundaries, pinned data/template checks, known reference/negative controls, actual original-weight equality, and the first accepted256-answer batch. Do not mistake a higher selected training return for improvement when the accepted problem mix changes.

## Methodology

- **Model:** Original `Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, thinking enabled. No checkpoint22or136optimizer/model restore.
- **Data:** All2499medium/hard rows from `ian-and-friends/tcs_v3@8e486f2d980d926fa5543efe7f1f2adf475ce3ea` in the ten eligible2023–2025FOCS/STOC and2023–2026SODAcohorts. There are636papers,1223writing questions and1276strategy questions. Entire FOCS/STOC2026cohorts stay excluded. No easy rows. Preserve natural row frequencies and shuffle. No static5+/7/7problem exclusion or unapproved difficulty mixture.
- **Frozen input:** Bundle SHA256`672878ff5fcea5afa2348f8d001b37726c70872febec3edfe52d8e11cd5d6ba9`, question-set key`e3dfc849fa8e92686b15969d2fdc77fb6be43009cb4ad497cbba93efc476882f`. Largest formatted prompt2036tokens fits90000output+98304context. All216medium templates/token counts exactly match the previous input. Existing held-out120metadata has zero question/paper overlap. No additional held-out content was read. This does not establish absence from pretraining.
- **Concrete examples:** The reproducible input bundle and seeded proposed panel preserve full formatted actor problems, references and rubrics. Read one full example per difficulty before any GPU submission. Actor input remains problem-only through the native thinking template. No reference, rubric or difficulty-selection label reaches the actor.
- **Online group rule:** For exactly8valid grades, reject if `all(score == 0)` or `sum(score >= 5) >= 7`. Otherwise keep the full group, including its zero and high-score answers. Scores1–4remain partial credit. An all-1or all-4group is retained as explicitly selected, though its centered quality advantage is zero. Cap-shaping advantages may differ. Malformed or failed grades remain errors. The native async buffer applies the callback before storing a group and advances rather than immediately recycling custom-filter rejections.
- **Training:** Retain async CISPO, learning rate1e-6, group8and global batch256. Each update consumes32retained problem draws, requiring a variable number of generated groups. Retain temperature1/top-p1/top-k−1,90koutput,98304context,96concurrent samples, staleness limit6, quality normalization and0.05centered cap advantage. Two trainer GPUs use tensor parallelism2and six rollout GPUs form three engines of two. All other model/optimizer/topology settings inherit the previous used config.
- **Judge:** Existing accepted labeled-reference v5, GPT-6Luna/high, unchanged prompt SHA256`8a3f737f10d43655d2cf6b64b7990d3841b75b0d5f8b6ad88971a3c351610926`. Its prior accepted limitations remain recorded. The new scope acceptance links the existing judge decision and actual medium/hard request. No new calibration pass is claimed. Use fixed training-only reference/empty/irrelevant controls. Audit reference warnings without rerolling valid grades. Never substitute provider/inference failures with0.
- **Proposed development evaluation — pending researcher selection:** Freeze32training-eligible questions from32distinct papers,8per difficulty/category stratum, seed20261205, with8answers per question per model. This provides16strategy and16writing questions. Panel SHA256`357f12957a044e2a2edf626248c2fa3053da9c5c60b7e37ff033a730b4effb8a`. It is not an unseen test set. Turn filtering off in both screens. Before uses original weights. After uses the actual verified final saved checkpoint, with its iteration recorded only after inspection. Each screen has256answers and zero updates. Do not reuse completed held-out tests to choose settings.
- **Metric and statistical test:** Proposed primary is after-minus-before mean normalized0–7credit over16strategy questions, weighted equally across medium/hard. Use10000paired question-bootstrap draws stratified by difficulty, seed20261205. All32papers are distinct. Report95%conditional intervals. Writing,5+fraction,7/7fraction and the strategy-minus-writing change are secondary, pointwise/unadjusted. One training seed means no training-seed or judge-error uncertainty. Keep a seeded raw proof beside each aggregate. These analysis details accompany the proposed development-panel decision.
- **Baselines and controls:** Original weights before updates. Reference should earn full credit unless an audited source gap explains otherwise. Empty/irrelevant answers should earn0. Preserve strict schema and exact question/weight identities. Verify three-engine source equality, each accepted group’s8members,32groups/256answers per update and no filter mutations to scores.
- **Seeds:** Preserve20261124for training and generation,20261205for development selection/bootstrap. Adaptive rejection changes draw consumption. Do not claim token-for-token paired generations.
- **Diagnostics:** Log reward before selection separately from retained reward, exact-zero and near-saturation rejection counts, accepted/drawn group counts, normalized variance, constant groups, score distributions by difficulty/category, distinct-paper/question exposure, tokens per accepted group, judge cost, full-policy entropy, reference divergence, trainer/rollout mismatch, effective sample size, clipping, gradient norm, learning rate, actual accumulation, direction probes, caps/lengths, staleness and actual changed-weight publications. Inspect real judged transcripts. Preserve every rejected completion and receipt.
- **Compute:** Preserve one12-hour8×MI350training allocation,96GPUhours maximum. Proposed before/after screens each reserve at most2hours on8MI350GPUs,32GPUhours combined. Training time excludes screening. The qualified single-MI21030-minute development queue cannot host this topology. List and compare compatible AMD capacity before submission. Do not add unqualified hardware or exceed these limits without review.
- **Resource protection:** Training requires90,696,450,048free bytes on AMD. The December8cleanup leaves142,744,416,256bytes free at the final verified check. The VM reserve was restored by evicting checksum-verified archived duplicates and pruning redundant package caches. Preserve the one-hour final-save margin, one final/failure checkpoint, and existing guards. No GPU submission while storage preflight fails. Keep final checkpoint22and original HF models protected.
- **Storage clearance completed:** The human approved removing only old136and64AMD copies. CPU601856removed121,154,725,400bytes after GCS SHA-256 and Box SHA1 checks. Current22and retained files remain unchanged. All cloud copies survive. [Cleanup receipt](evidence/approved_checkpoint_cleanup_result_20261208.json).
- **Supervision/publication:** Existing deterministic scorer/tunnel/supervisor/save guards, owning-thread allocation/completion hooks and deep reviews every2hours. No queue spinning or duplicate job. Record every actual submission immediately. Keep native/W&B optimizer axes aligned in`geney/tcs-async-rl`. Use Flame GCS as primary archive. Publish each closed raw model solution before its judge call. Publish grades and provider/rubric receipts separately with the same example ID and raw receipt. Fully restore-check copies before VM eviction. Archive original final checkpoint weights before results-only export. Record generation-pinned receipts. Existing private HF/Box paths remain historical archives.

## Results

No new generation, judge calls, optimizer updates or GPU job have run. The prepared corpus passes hashes, cohort boundaries, rubric checks and context limits. All216overlapping medium templates agree exactly with the previous run. Five focused filter/notification tests and four paired-comparison tests pass. The selected raw0–7filter retains partial groups and does not create adaptive group sizes. New code has not yet been validated inside a new GPU allocation.

## Planned plots

- Before/after strategy credit, then writing credit, with labeled95%paired intervals and raw examples.
- Drawn and selected reward in separate plots, plus group rejection/acceptance versus actual GPU time.
- Score histograms, normalized within-group variance and constant groups by difficulty/category.
- Entropy, reference divergence, mismatch and clipping separately.
- Caps, generated tokens, tokens per accepted group, coverage and staleness separately.

## Global takeaways

Not measured. The researcher owns interpretation. The5+sampling label does not certify a complete proof. Selection changes the training distribution and may reduce useful updates per hour when generation dominates.

## Next steps

Freeze the approved training execution snapshots, stage the qualified code on AMD, submit once and supervise through saving, immutable GCS archives and W&B verification. The user said “submit then” on December8. Do not add an optional evaluation GPU phase or change the training split. Preserve the earlier plan and proposed configuration byte for byte.

## December8launch authorization and archival implementation

The direct human instruction “submit then” authorizes the selected training job.
The original draft remains at`PLAN_MEDIUM_HARD_GROUP8_20261205.md`(SHA256`acdc13ccbfe1872fe119247515cd475a0348cefdcc5aa21da8a35edaf607fedc`).
The approved configuration is`rl_medium_hard_group8_v1.json`. Training arguments, model, judge prompt, rewards, filter, seed, data and12-hour limit remain as selected. New code adds GCS raw-before-grade and matching graded receipts, bounded cloud concurrency4, full streamed restore checks, terminal scorer draining, final weight archival and training-specific owning-thread notifications. These are storage/supervision changes.
