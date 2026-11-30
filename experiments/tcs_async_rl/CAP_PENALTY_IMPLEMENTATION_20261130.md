# Bounded cap contribution: implementation and CPU checks

The approved cap contribution is implemented as an opt-in TCS hook.
It preserves judge grades and existing quality standardization.
The [decision record](CAP_PENALTY_DECISION_20261130.md) owns the objective specification.
The runtime coefficient and protocol are defined in [cap_penalty.py](cap_penalty.py).

CPU replay covered all 3,584 recorded answers in 112 question groups across 28 durable TCS updates.
The largest absolute cap contribution was 0.0484375.
The largest error against independent arithmetic was 4.13e−7.
All grades remained unchanged, including 33 capped answers with full credit.
Six formerly tied-quality groups received different learning weights.
These are checks of the transformation, not evidence of model improvement.

One group was selected with random seed 20261130 for the saved example.
It contained five capped answers among 32 answers.
A capped answer retained its grade of 4/7.
Its quality advantage was 0.139040, its cap contribution was −0.042188, and its combined advantage was 0.096852.
The complete score vector and all components are in the verification artifacts.

All 78 selected CPU tests passed.
They cover mixed and tied scores, shuffled question groups, identical response lengths with different finish statuses,
configuration validation, exported components and merging metrics into one optimizer-coordinate row.
Ruff and whitespace checks passed.
The tests execute production pure normalization functions without loading Ray or an inference engine.
No GPU optimizer update was tested or submitted.

The [verified artifact archive](https://huggingface.co/datasets/3N3G/internalization-runs/tree/7500abe08b4e0d9dbef4059432c7e5280350f8d7/miles/cap-penalty-implementation-check-20261130-v1)
contains all replayed components, the random example, source code, tests and AMD deployment checks.
All nine files, totaling 1,459,475 bytes, passed immutable readback verification.

## Enable in a fresh run configuration

Merge [cap_penalty.overrides.json](cap_penalty.overrides.json) into a new configuration's `overrides` dictionary.
The fragment changes only the reward-processing and rollout-logging hook paths.
It does not define a GPU allocation or reuse a spent budget.
Keep historical run configurations unchanged.
The existing launcher validates the paired hooks and normalization settings before model startup.
Later advantage standardization is rejected because it could amplify the cost.

Raw rewards remain rubric points in [0,7].
The native metric stream records normalized quality, within-question quality variance, cap rate, cap cost,
quality advantage, cap contribution and combined advantage separately.
The existing VM writer publishes one merged row per optimizer update.
Curated `return/*` and `policy/*` metrics expose the main components.
Compressed rollout JSON includes each answer's components under `metadata.tcs_cap_penalty`.
W&B setup records the protocol, coefficient, formula and hook paths.
