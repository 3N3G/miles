# Original and trained Qwen3.5-4B on held-out TCSBench2026

We tested whether 23 reinforcement-learning updates improve performance on 120 held-out TCS questions. Each model generated eight answers per question, giving 960 answers per condition. The trained model used actual checkpoint 22. Evaluation performed zero further optimizer updates. There are 119 hard questions and one medium question, from 83 papers. No question or paper overlaps the training bundle.

| Mean rubric credit | Original | After 23 updates | Change, percentage points (95% interval) |
|---|---:|---:|---:|
| All 120 questions | 4.52% | 5.33% | +0.80 [+0.34, +1.30] |
| Proof writing, 60 questions | 2.89% | 4.43% | +1.55 [+0.86, +2.29] |
| Proof strategy, 60 questions | 6.16% | 6.22% | +0.06 [−0.65, +0.74] |

Mean raw score rose from 0.317/7 to 0.373/7. **Both models produced 0/960 full-credit answers.** Proof writing accounts for 52 of the 54 additional rubric points. Token-cap counts fell from 71 to 46. Mean output length rose from 50,970 to 52,845 tokens.

The frozen judge was GPT-6 Luna with high reasoning effort, labeled references and weighted binary rubric items. Both arms used thinking, temperature 1, top-p 1, disabled top-k and a 90,000-token output cap. Intervals use 10,000 paired paper-cluster bootstrap draws, stratified by conference. They exclude judge error and variation across training seeds. Category intervals are unadjusted.

The seeded raw audit found real limitations. Both tomography answers falsely claim the donated estimator is low rank. They received 0/7 and 1/7 because of conditional-credit handling. A graph answer also received one unjustified point, verified by a three-vertex counterexample. Identical reference controls received 7 and 4. These are score-visible assistant checks, not blind calibration. Scores remain unchanged.

See [full details](https://huggingface.co/datasets/3N3G/internalization-runs/blob/ae2515fe23f89f5d04a7c8a8d677f2def5630e74/miles/heldout120-4b-matched-20261205/DETAILS.md), [all 120 question results](https://huggingface.co/datasets/3N3G/internalization-runs/blob/ae2515fe23f89f5d04a7c8a8d677f2def5630e74/miles/heldout120-4b-matched-20261205/per-question.csv), [raw proof audit and examples](https://huggingface.co/datasets/3N3G/internalization-runs/blob/ae2515fe23f89f5d04a7c8a8d677f2def5630e74/miles/heldout120-4b-matched-20261205/raw-proof-review.json), and [exact statistics](https://huggingface.co/datasets/3N3G/internalization-runs/blob/ae2515fe23f89f5d04a7c8a8d677f2def5630e74/miles/heldout120-4b-matched-20261205/comparison.json).

[Verified full comparison archive](https://huggingface.co/datasets/3N3G/internalization-runs/tree/ae2515fe23f89f5d04a7c8a8d677f2def5630e74/miles/heldout120-4b-matched-20261205) contains all16sampled transcripts,6figures,1920grade checks and immutable source receipts.

[W&B evaluation](https://forge.coreweave.com/wandb/geney/tcs-async-rl/runs/tcs-heldout120-4b-matched-20261205) uses completed-training-update coordinates0and23.

[Final archive with publication receipts](https://huggingface.co/datasets/3N3G/internalization-runs/tree/bb3a92aa06ba33f9371a858adcd72b54f67a4642/miles/heldout120-4b-matched-20261205) preserves the verified W&B file hashes and terminal checks.
