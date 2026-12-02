# Cap-penalty training stopped before its final evaluation

The run ended on a judge-request error before saving a new checkpoint.
It cannot answer whether the cap penalty improves completion or proof quality.

We resumed Qwen3.5-4B from checkpoint 136 on 236 TCS task variants: 20 easy and 216 medium.
Each update used four questions, 32 answers per question, and a 90,000-token response cap.
GPT-6 Luna, with high reasoning effort, graded the supplied seven-point rubrics.
The change added a centered 0.05 cap cost after quality standardization.
Other scientific settings stayed fixed.

The allocation ran for 4h 41m 35s on eight MI350 GPUs.
It completed 14 optimizer updates and 1,792 answers across 56 task variants.
Recorded optimizer metrics were finite.
Both probes measured positive objective gains on the optimizer’s own batch.
Scores varied within 53/56 question groups under the fixed judge.
These batches contained different questions, so their changing returns do not measure learning.

There were 467 capped answers out of 1,792 (26.1%).
One [raw answer](https://huggingface.co/datasets/3N3G/internalization-runs/blob/30e6d04651b1e4ad01270cb9e54af40b58b35545/miles/cap-penalty-236-v1/hourly-reviews/fullcredit-group-142-capped-case.json)
derives the correct universal-hashing bound, then repeats “I'll write the response” 9,391 times.
It received 7/7 for the mathematics and cap advantage −0.0484375 for failed stopping.

One judge API request returned HTTP 400.
The reward service returned 502, and the asynchronous producer stopped.
The code did not substitute zero for the error.
Saving was configured for the end of the allocation, and the failure occurred before that save.
Those 14 updates cannot be resumed. The source checkpoint remains intact.

The final screen on the fixed questions did not run.
There is one training seed and no estimate of a learning effect.
FOCS 2026 and STOC 2026 remain unread.

The [repair](CAP_INFERENCE_REPAIR_20261202.md) passed 50 CPU tests and a real saved-answer scorer check.
It adds bounded failed-request retries and saving of completed state after rollout failure.
The replacement preserves the scientific recipe and cumulative compute and judge limits.
The [operational record](OPERATIONS_CAP_REPAIR_20261202.md) links execution and archive evidence.
