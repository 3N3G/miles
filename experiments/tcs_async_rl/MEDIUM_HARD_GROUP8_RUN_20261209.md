# Medium and hard proof training with online group filtering

The original Qwen3.5-4B completed eight reinforcement-learning updates on medium and hard TCS problems. This run checks training with an online difficulty filter. It does **not** measure a before/after improvement.

The available corpus contained 216 medium and 2,283 hard questions. All FOCS/STOC 2026 questions stayed excluded. Each update used 32 retained problems, with eight sampled answers each. The filter rejected eight exact zeros, or at least seven scores of 5/7 or higher. Sampling then moved to a fresh problem. The frozen setup used asynchronous CISPO, batch 256, learning rate 1e-6, thinking enabled, temperature 1, top-p 1, no top-k restriction, and a 90,000-token answer cap. GPT-6 Luna with high reasoning graded the fixed seven-point rubric.

Training consumed 2,048 answers from 256 distinct questions. Their mean score was 0.725/7. Medium answers averaged 1.515/7 across 328 answers. Hard answers averaged 0.574/7 across 1,720 answers. The sampling windows rejected 437 all-zero and five near-perfect groups. These selected training scores are not test scores. Different questions entered each update, and this single run provides no matched improvement estimate or seed-level error bars.

Across all 5,878 generated answers, including unused answers, the mean was 0.332/7. Of 732 complete groups, 454 had eight exact zeros, 272 passed the filter, and six were near-perfect. Six further groups were incomplete at shutdown. This is a generation inventory, distinct from the 256 groups used for updates. The [final sample review](evidence/medium_hard_review05_20261209.json) includes both distributions and exact sample-ID deltas.

A raw proof check supported one full-credit construction: on two equally likely points, a constant predictor had zero residual correlation, while a concept had correlation 1/2. Every postprocessing of that predictor had correlation zero. Two inspected answers used this construction on the same paper. Both groups were filtered. This supports those particular grades, not population judge accuracy.

The run used 80.74 GPU-hours and saved iteration 7 after the planned resource-stop request. All 876 native scalars match the eight finished [W&B rows](https://forge.coreweave.com/wandb/geney/tcs-async-rl/runs/261209-042507-228-native). Entropy, gradients, and likelihood mismatch remained stable.

All 5,878 generated answer records and 12 controls have matched, fully restored raw and graded cloud receipts. The original checkpoint archive restored all 15 files, totaling 60.68 GB. The results archive restored all 28,533 files. Their frozen input, configuration, and judge-prompt hashes match the run. The supervisor and scorer closed successfully. [Final receipts and verification](evidence/medium_hard_finalization_20261209.json) record both immutable cloud generations. No final evaluation has been selected.

See the [frozen plan](PLAN_MEDIUM_HARD_GROUP8_20261208.md), [terminal audit](evidence/medium_hard_terminal_20261209.json), and [proof audit](evidence/medium_hard_review04_20261209.json) for methods, exact metrics, and operational evidence.
