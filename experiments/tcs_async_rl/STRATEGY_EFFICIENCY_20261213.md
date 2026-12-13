# Where the 4B proof run spent its time

The [medium and hard run](MEDIUM_HARD_GROUP8_RUN_20261209.md) spent 186.4 of 298.2 million response tokens on groups that failed the online filter. This counts all 732 complete groups. Another 22 answers belonged to six unfinished groups.

The 256 groups that reached the optimizer included 156 hard proof-strategy questions. On 97 of those, even the best answer scored 1/7. Standardizing scores within each question can give one 1 among seven zeros the same quality advantage as one 7 among seven zeros. The separate cap adjustment can still differ.

Only 3 of 1,248 hard strategy answers used for training earned at least 5 points. I read all three.

- Two 5/7 answers on polynomial greatest common divisors used derivative thresholds to recover repeated roots. One correctly counted every threshold up to the smaller multiplicity. Neither justified multiplying polynomial coefficient vectors within the circuit bounds.
- One 6/7 answer reduced uncovered lattice points to boxes. It allowed up to $m^{|C_{min}|}$ choices and assumed few minimal vectors. The problem supplies no such bound. For example, $(i,B-i)$ for $0\le i\le B$ are pairwise incomparable. The judge explicitly denied the running-time point.

These examples show both mathematical progress within an answer and the limits of a high score. They do not measure change across training.

## Can history predict useful variation?

For each hard strategy question, split eight answers by sample ID. Use the first four to predict whether the remaining four earn different scores.

| First four | Varied scores on next four | Varied and reached 2 on next four |
|---|---:|---:|
| Varied and reached at least 2 | 32/40 | 22/40 |
| All other cases | 85/301 | 24/301 |

The difference in variation was 51.8 percentage points. The exploratory 95% interval was 38.4 to 64.3 points across 10,000 resamples of 271 papers. Both halves came from one visit. The cutoff was explored on these data. Predicting the next policy could be harder.

For example, two seeded draws gave scores 0,3,0,1 then 0,0,4,0 on medial-axis stability and 0,1,0,0 then 0,0,0,2 on clustering. The second question would have been missed. Keep some fresh problems. [GRESO](https://arxiv.org/abs/2506.02177) also uses prior scores to save generation on math tasks. Its speed gains do not transfer automatically to proof grading.

## Timing and reproducibility

The eight updates averaged 48.0 minutes waiting and 27.1 minutes computing. Rollouts ran concurrently throughout. The six rollout GPUs averaged over 99.9% busy across 584 snapshots. Both trainer GPUs averaged 36.4%. Across 7,045 visible decode records, engines averaged 29.8 active requests and never reported a waiting request. These logs are deduplicated. They cannot establish the optimal batch for decoding.

The scoring ledger had 5,792 paid reservations including controls. Median reservation duration was 6.32 seconds. Summed durations equal about 1.5 concurrent calls over the training window, below the limit of eight. This cannot separate cloud transfers from generation wait. Weight publication took 3.23 seconds total.

The [scoring hook](reward_hook.py) now sends the saved JSON directly. On this VM I alternated 12 fresh writes per method per sample, including gzip and request encoding. Median times fell from 172 to 83 ms on sample 5728 and 66 to 34 ms on sample 5842. Parsed requests, persisted filenames and cloud raw identities matched. No network or GPU speedup was measured.

Reproduce [counts and projections](evidence/strategy_efficiency_20261213.json) with `python -m experiments.tcs_async_rl.strategy_efficiency ~/.cache/miles/tcs-async-rl/runs`. The [proposed pilot](PLAN_STRATEGY_EFFICIENCY_20261213.md) has not run.
