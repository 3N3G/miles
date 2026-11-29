# Exact-reward math control: final results

Both configurations completed 250 optimizer updates. Their final accuracy gains remain uncertain. These runs do not establish reliable improvement.

The later [elapsed-time comparison](GSM8K_TIME_COMPARISON.md) places the measured validation points on a common GPU-time axis. The original endpoints below remain unchanged.

We trained fresh Qwen2.5-0.5B-Instruct weights on 7,217 GSM8K questions, with 256 fixed validation questions and one training seed per configuration. Rewards checked boxed numeric answers. Responses were capped at 1,024 tokens. No paid judge was used. The official test split remained unread.

| Configuration | Initial correct | Final correct | Change, percentage points | 95% interval |
|---|---:|---:|---:|---:|
| Reference | 172/256 (67.2%) | 185/256 (72.3%) | +5.08 | 0.00 to 10.16 |
| Asynchronous CISPO | 168/256 (65.6%) | 177/256 (69.1%) | +3.52 | −2.34 to 9.38 |

Intervals resample paired validation questions. They do not measure training-seed variation. Corrected paired-test p-values were 0.158 and 0.595. We used the final evaluations, including scores below earlier peaks.

The reference consumed 64,000 answers at 32 questions ×8 answers per update. The asynchronous configuration consumed 32,000 at four questions ×32 answers. It used clipped importance weights, the CISPO policy loss. Filtering, sampling and scheduling also differed. This comparison cannot isolate one loss function.

Seeded examples show improvements and regressions. The reference corrected a handcuff-task total from 24 to 42 minutes. The asynchronous model corrected a vacation answer from 18 to five days: 21 total days minus 16 elsewhere. It also changed a correct apple count of 42 to 66. These examples were sampled within outcome categories.

Optimizer-direction, weight-publication, probability-support and logging checks passed. Some improvement came from answer formatting. The [process audit](GSM8K_CONTROL_AUDIT_20261128.md) records remaining limits, including one ambiguous training question.

The [approved plan](GSM8K_CONTROL_PLAN_20261126.md) owns the protocol. [Reference artifacts](https://huggingface.co/datasets/3N3G/internalization-runs/tree/a5629569af75f609a3a50e78c74c41e354a21223/miles/gsm8k-reference-v4) and [asynchronous artifacts](https://huggingface.co/datasets/3N3G/internalization-runs/tree/732c50d692072a76c62a2870b087ebab64e44aa3/miles/gsm8k-cispo-v2) include raw answers and figures. This small-model control does not validate Qwen3.5, long-context training or the TCS judge.
