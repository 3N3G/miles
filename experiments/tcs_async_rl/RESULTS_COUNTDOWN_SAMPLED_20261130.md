# Countdown: repeated sampled comparison

The selected Qwen3.5-4B checkpoint solved **399/516 protected answers (77.3%)**, versus **358/516 initially (69.4%)**.
The gain was **7.9 percentage points**, with a **95% interval of +1.6 to +14.5**.
The three evaluation blocks gained 7.0, 11.6 and 5.2 points.

We compared eight saved reinforcement learning policies.
Training used 2,400 solvable questions, or 3,200 questions including 25% certified impossible cases.
Each policy completed 18–25 optimizer updates with one training seed.

Development evaluation used 96 solvable and 32 impossible questions.
Each policy generated six fresh answers per question, across three engine starts.
The table gives solvable-rate gains against matched initial models, in percentage points.
Brackets contain 95% intervals.

| Training data / normalization | GRPO gain | CISPO gain |
|---|---:|---:|
| Solvable only | +6.9 [+1.0, +13.2] | +4.9 [-1.0, +10.8] |
| 25% impossible | +1.9 [-5.0, +8.7] | -1.2 [-7.3, +4.7] |
| 25% impossible, give-up tool | +1.6 [-4.0, +7.3] | -3.5 [-9.2, +2.3] |
| Solvable, group standardization | +4.7 [-0.5, +9.9] | -1.6 [-7.3, +4.3] |

The initial solve rate was 69.8% with check-only tools and 71.9% with give-up.
The fixed rule selected solvable-only GRPO by its highest development solve rate.
We froze that choice before protected inference on 86 solvable and 60 impossible questions.
These questions were excluded from training and development.
No training or prompt changes followed selection.

Intervals resample paired original questions and evaluation blocks, using 10,000 draws.
They do not measure variation across training seeds.
The exploratory table does not establish a general ranking of the training methods.

On the protected set, shaped return rose from −0.063 to +0.014.
Caps fell from 59.1% to 54.3%.
Invalid calls rose from 2.11 to 2.57 per trajectory.

One uniformly selected correction solves target 37557 with `27 * (81 * 18 - 67)`.
The supplied numbers were [18, 27, 33, 42, 46, 67, 69, 80, 81, 87].
The initial answer capped at 16,384 tokens.
There were 86 corrections and 45 regressions among the 516 paired solvable answers.
[Both sampled change categories include complete transcripts](https://huggingface.co/datasets/3N3G/internalization-runs/blob/b4b898af0e952980c08333214f835017020bdfac/miles/countdown-sampled-protected-20261130-v1/changed-outcome-examples.json).

All **10,584 trajectories** passed coverage, source-parameter and reward checks.
Every successful action passed an independent arithmetic check.
The measurement used **28.94 GPU-hours**. All 51 reservations are terminal, including 14 preserved failures or retirements.

[Methods](DETAILS_COUNTDOWN_SAMPLED_20261130.md) · [Development results](https://huggingface.co/datasets/3N3G/internalization-runs/blob/cb8af26a231e6a615895847db9549e795ce9c4ba/miles/countdown-sampled-development-20261130-v1/README.md) · [Protected results](https://huggingface.co/datasets/3N3G/internalization-runs/blob/b4b898af0e952980c08333214f835017020bdfac/miles/countdown-sampled-protected-20261130-v1/README.md) · [Archive index](https://huggingface.co/datasets/3N3G/internalization-runs/blob/c1b3b1ca38ec7191d5471809f0ec6cd846d378c5/miles/countdown-sampled-result-index-20261130-v1/result-index.json).

W&B: [development](https://forge.coreweave.com/wandb/geney/tcs-async-rl/runs/countdown-sampled-development-20261130), [protected](https://forge.coreweave.com/wandb/geney/tcs-async-rl/runs/countdown-sampled-protected-20261130).
