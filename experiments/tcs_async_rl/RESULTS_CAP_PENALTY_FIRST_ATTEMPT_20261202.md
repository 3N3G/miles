# Cap-penalty training stopped before its final evaluation

The run ended on a judge-request error before saving a new checkpoint.
It cannot answer whether the cap penalty improves completion or proof quality.

We resumed Qwen3.5-4B from checkpoint136 on236 TCS tasks:20 easy and216 medium.
Each update used four questions with32 answers each, a90000-token response cap, and the existing Luna/high seven-point rubric.
The change added a centered0.05 cap cost after question-wise quality standardization.
All other scientific settings stayed fixed.

The allocation ran4h41m35s on eight MI350 GPUs.
It completed14 optimizer updates and1792 answers on56 task variants.
All recorded optimizer metrics were finite. Both measured update-direction probes favored positive-advantage answers.
Scores varied within53/56 question groups under the frozen judge.
These diagnostics show an active training signal, rather than a measured quality improvement.

There were467 capped answers out of1792 (26.1%).
One [raw example](https://huggingface.co/datasets/3N3G/internalization-runs/blob/30e6d04651b1e4ad01270cb9e54af40b58b35545/miles/cap-penalty-236-v1/hourly-reviews/fullcredit-group-142-capped-case.json)
proves the universal-hashing bound correctly, then repeats “I'll write the response”9391 times.
It receives7/7 for the mathematics and negative cap advantage−0.0484375 for failed stopping.
This illustrates why rubric quality and completion need separate measurements.

A provider HTTP400 became a reward-service HTTP502 and ended the asynchronous producer.
No infrastructure failure became a zero reward.
The single-final-save policy had not saved the new model or optimizer state, so those14 updates cannot be resumed.
The original checkpoint remains intact.

The fixed-question after-training screen did not run.
There is one training seed, no learning-effect interval, and no before/after quality conclusion.
FOCS2026 and STOC2026 remain unread.

The [bounded repair](CAP_INFERENCE_REPAIR_20261202.md) passed50 CPU tests and a real saved-answer scorer check.
It adds bounded failed-request retries and opt-in saving of completed state after rollout failure.
The replacement keeps the same scientific recipe and the original cumulative compute and judge limits.
Detailed execution and archive evidence live in the [operational record](OPERATIONS_CAP_REPAIR_20261202.md).
