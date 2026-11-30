# Interim Countdown comparison: first engine start only

The first measurements show positive point changes, with uncertainty that includes zero. The full three-start comparison remains unfinished. This snapshot makes no policy selection.

Countdown selects exactly four of ten cards, each once, using +, −, × or ÷. Every intermediate value must be a positive integer.

This pilot compares group relative policy optimization (GRPO) and clipped importance sampling policy optimization (CISPO) on Qwen3.5-4B. The full plan covers eight trained policies and two initial tool conditions.

Five zero-update evaluations completed: two initial-model tool conditions and three saved trained policies. Each generated two primary answers on the same 96 solvable and 32 impossible development questions, plus 32 separate replay-control answers. All 1440 trajectories passed reward replay. Every recorded successful expression passed an independent arithmetic and model-action check.

Sampling used temperature 1, thinking enabled, a 16,384-token trajectory limit, 32,768-token context and 40 tool calls. The initial check-only model solved 136/192 primary solvable answers (70.83%). The initial model with the give-up tool solved 139/192.

| Training condition | Durable updates | Primary solves | Gain, percentage points | Conditional 95% interval |
|---|---:|---:|---:|---:|
| Solvable-only GRPO |25|144/192|+4.17|−3.13 to+11.46|
| Solvable-only CISPO |25|143/192|+3.65|−4.17 to+10.94|
| Mixed GRPO |20|140/192|+2.08|−5.73 to+9.90|

Intervals use 10,000 paired resamples of original questions. They condition on this engine start. They omit restart and training-seed uncertainty. All training used one seed. The final analysis will include three starts and two primary answers per question per start.

A seeded sample of successful answers selected the same target 2890 for both losses. Available cards were [3,4,13,20,21,34,39,48,68,82]. GRPO first used five cards, then solved with `34*(68+4+13)`. CISPO solved on its first check with `68*(39+3)+34`. These conditional examples illustrate tool behavior, not typical outcomes. Full inputs, reasoning and feedback are in[examples](examples/).

The 146 protected questions remain excluded from these measurements. Their final comparison starts only after the complete development analysis freezes.

[Verified interim W&B run](https://forge.coreweave.com/wandb/geney/tcs-async-rl/runs/countdown-sampled-interim-20261130)

[Immutable raw snapshot](https://huggingface.co/datasets/3N3G/internalization-runs/tree/e341fdaeab5d451a0a8bd0bc9e3bb28063c9838e/miles/countdown-sampled-interim-20261130-v1)
