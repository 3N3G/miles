# Approved cap contribution and optimizer follow-up

The user approved a centered cap contribution after quality standardization on 2026-11-30.
The selected coefficient is 0.05 in advantage units.
For each question group, let `C_i` equal one for a capped answer and zero otherwise:

`A_i = existing_quality_advantage_i - 0.05 * (C_i - mean(C))`

Each added term has magnitude at most 0.05 and group mean zero.
Preserve the existing quality normalization. Do not standardize the cap term afterward.
Log quality scores, cap fraction, quality advantage, cap contribution and total advantage separately.
The [implementation record](CAP_PENALTY_IMPLEMENTATION_20261130.md) describes the opt-in hooks and CPU verification.
Historical configs and scores remain unchanged. No new training run has been submitted.

The lower raw TCS reward variance does not justify a learning-rate increase.
TCS standardizes each question group's rewards. Both main Countdown runs disable that standardization.
Reconstructing the relative weights from the [saved training groups](REWARD_VARIANCE_AUDIT_20261130.md) gives:

| Training run | Mean within-question population variance of relative learning weights |
|---|---:|
| TCS | 0.873603 |
| Countdown GRPO | 0.323883 |
| Countdown CISPO | 0.318860 |

These calculations apply the recorded centering and standardization to saved rewards.
They exclude token-loss reductions, likelihood ratios, clipping, KL terms and parameter gradients.
They are not estimates of gradient variance or a controlled task comparison.

Recommendation: retain TCS learning rate `1e-6` and batch size 128, comprising four questions with 32 answers each.
Test the cap contribution as one change. Evaluate proof quality separately from cap avoidance.
Use entropy, divergence, gradient norm and fixed-question quality curves to inform any later optimizer adjustment.
No optimizer change or new GPU allocation was selected by this decision.
