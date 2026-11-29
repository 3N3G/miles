# GSM8K control compared by elapsed GPU time

Near 13 minutes, the recorded accuracies are one question apart. This time-based view does not establish an accuracy advantage.

Both runs used fresh Qwen2.5-0.5B weights, eight GPUs, the same numeric reward and 256 fixed validation questions. This is a posthoc comparison of existing measurements. No new training was run.

| Configuration | Updates | Evaluation finished after allocation start | Correct | Accuracy |
|---|---:|---:|---:|---:|
| Reference | 60 | 13m 09.8s | 176/256 | 68.75% |
| Async CISPO | 250 | 12m 31.6s | 177/256 | 69.14% |

These are the nearest recorded reference and CISPO endpoint evaluations. Selection used timestamps, not scores. Their times differ by 38.2 seconds. The paired accuracy gap is +0.39 percentage points, with a descriptive 95% question-bootstrap interval of −4.69 to +5.47 points. One training seed does not measure repeatability.

The shorter allocation lasted 12m49s, or 1.71 GPU-hours. Strictly within that budget, the latest reference evaluation was 174/256 at 10m02.5s. Its next evaluation finished 20.8 seconds after the budget. We did not interpolate an accuracy at exactly 12m49s.

Timing includes startup, training, evaluations and checkpointing. It excludes queueing and previous failed attempts. Native evaluation timestamps were matched to optimizer weight versions and portable answer records. W&B client runtimes were not used.

Seeded raw examples show differences in both directions. CISPO solved a bicycle round trip as three miles; reference answered 20/3. Reference correctly subtracted 11 purchased bottles from 35; CISPO added them and answered 46. Examples were sampled within disagreement categories.

[Curves, raw examples and verified timing records](https://huggingface.co/datasets/3N3G/internalization-runs/tree/251fc8b060b2c7ada56e54492773e1724f6ebebd/miles/gsm8k-time-comparison-v1) preserve all measured points. [Exact measurements](evidence/gsm8k_time_comparison_v1.json) record the checkpoint gaps and input hashes.

The original [250-update analysis](RESULTS_GSM8K_CONTROL_20261128.md) is unchanged. Batching, filtering, sampling and loss also differ. No CISPO training was observed beyond 12m49s. A comparison where both train for 51 minutes would require a longer CISPO run.
