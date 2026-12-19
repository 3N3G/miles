# Qwen3.5-4B earned more partial credit on new papers

After 15 reinforcement learning updates, the mean rose from **0.227 to 0.270 out of 7** on 64 hard proof-strategy questions. The change was **+0.043**. The 95% paired bootstrap interval ran from **−0.002 to +0.086**. It includes zero.

Each question came from a different paper outside training. Both models sampled eight answers per question. GPT-6 Luna graded each final answer against a labeled reference and rubric hidden from Qwen.

| Validation measure | Original | After 15 updates |
|---|---:|---:|
| Any credit | 92/512 | 113/512 |
| Credit for the preselected central step | 3/512 | 2/512 |
| At least 5/7 | 0/512 | 0/512 |

Of the 22 extra points, 21 came from more answers clearing zero. In a blinded review of 16 answer pairs, neither model justified the central step in any pair.

**One sampled pair** asked for one choice per block with interval error at most one for unit weights. The original chose the “smallest index” and earned 2/7. The trained model chose the largest fractional value and earned 1/7. Both rules fail on nested pairs (1,6), (2,5), (3,4). Give each first index mass 0.6 and each second index 0.4. Both select all three first indices. Their prefix error is 3 − 1.8 = 1.2.

Training also rewarded partial arguments. A [shortest-path answer](STRATEGY_TRAINING_DETAILS_20261219.md) earned 2/7 despite assuming a solver could return all negative cycles.

The separate 16 training-pool questions rose from 0.727 to 0.883. One question contributed 65% of that increase. An archive error interrupted the single training run after 3 hours 44 minutes. Proof writing and the 2026 benchmark remain untested in this comparison.

[Validation changes by paper](evidence/strategy_validation_changes_20261219.pdf) · [Fitting changes by question](evidence/strategy_fit_changes_20261219.pdf) · [Methods, examples and score distributions](STRATEGY_COMPARISON_DETAILS_20261219.md)
