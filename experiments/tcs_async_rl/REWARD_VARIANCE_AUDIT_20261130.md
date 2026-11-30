# Training reward variance and a possible cap penalty

TCS rewards varied within questions. Their normalized variance was lower than Countdown's solve variance.
This rules out universally constant rewards. It does not show that the judge measures proof quality correctly.

This audit used saved training groups, with no new training or judging.
TCS includes 28 durable updates, 109–136, with four questions and 32 answers per question.
Countdown includes all 25 updates of each solvable-only policy, with eight questions and eight answers per question.
These are different tasks and training histories, not a controlled comparison.

| Training answers | Within-question population variance | Within-question sample variance | Constant quality groups |
|---|---:|---:|---:|
| TCS, rubric score / 7 | 0.047632 | 0.049168 | 11/112 |
| Countdown GRPO, solve indicator | 0.103750 | 0.118571 | 92/200 |
| Countdown CISPO, solve indicator | 0.102734 | 0.117411 | 82/200 |

Each entry averages variances computed separately for each question group.
Population variance divides by group size. Sample variance divides by group size minus one.
The latter corrects the finite-group-size bias when comparing groups of 32 versus eight.
These are descriptive estimates, not confidence intervals over independent training seeds.

All three quality scores range from zero to one.
Countdown's actual training return also subtracts cap and tool costs.
Its within-question sample variance was 0.370152 for GRPO and 0.364411 for CISPO.
Those returns include negative values, down to −1.090 and −1.044 in these samples.
Thus, a ceiling of one does not make their reward range equal to TCS's.

TCS variance across all 3,584 answers was 0.164197.
Question-group mean differences account for 71.0% of that variance.
This decomposition describes the changing question mix. It does not establish its causal effect on learning.

## Penalty proposal, not an executed experiment

Countdown already charges a 0.5 cap cost, plus tool costs.
TCS has no explicit length or cap cost.
I recommend testing a cap-only contribution before charging for every generated token.
A token cost also discourages long correct proofs.

The offline counterfactual `score/7 − 0.05 × capped` raised TCS's within-question population variance to 0.051501.
It distinguished six previously constant-quality groups: five scored zero, and one scored seven.
This creates completion preference, not evidence of improved mathematical quality.
Caps were reconstructed from lengths of 90,000. Each question's count matches its recorded cap count.

Existing TCS training standardizes each group's rewards by its sample standard deviation.
Under that rule, the counterfactual produced an absolute advantage of 5.48 in one formerly tied group.
Thus a small raw cost does not guarantee a small training contribution.
One candidate is a centered cap contribution bounded by 0.05, added after existing quality standardization.
That is a different objective from standardizing the combined reward. It needs an explicit selection before a new run.
Keep quality, cap rate, cost and combined return as separate logged metrics.

## Reproduction and checks

The analysis owner is [reward_variance_audit.py](reward_variance_audit.py).
The [verified archive](https://huggingface.co/datasets/3N3G/internalization-runs/tree/bf3e7bb6e84dd31521c938f274615fd7e0f04b4f/miles/training-reward-variance-20261130-v1)
contains the exact score arrays, lengths, summary and source checksums: five files, 380,064 bytes.
TCS uses previously derived consumed-trace caches. It excludes discarded updates 125–127 from the first allocation.
All 50 Countdown traces were read back from AMD and checked against their immutable archive size and SHA-256.
Independent checks verified the population-variance decomposition and finite-group-size correction.
Four arithmetic fixtures covered binary rewards, pure question-mix variance, mixed variance and tied-quality penalty amplification.
No saved score, training configuration, checkpoint, prompt or reward implementation changed.
