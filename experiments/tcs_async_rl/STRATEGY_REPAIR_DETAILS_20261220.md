# What changed during resumed proof-strategy training?

## Matched training questions

Each visit generated eight answers before filtering. We compared 16 answers per question in each window. The [monitoring rule](PLAN_STRATEGY_EFFICIENCY_20261213.md#conditional-24-hour-training-budget) used the latest four complete passes. A pass means one group for every training question. We skipped interrupted passes and never filled in missing answers.

| Training questions | Answers per window | Earlier mean / 7 | Later mean / 7 | Paired change ± SE | Earlier ≥2 | Later ≥2 |
|---|---:|---:|---:|---:|---:|---:|
| All 151 hard | 2,416 | 0.661 | 0.776 | +0.116 ± 0.028 | 399 | 489 |
| 64 hard selected for prior variation and partial success | 1,024 | 1.086 | 1.305 | +0.219 ± 0.059 | 316 | 394 |
| 87 hard originally sampled without prior exposure in the mixed run | 1,392 | 0.348 | 0.388 | +0.040 ± 0.019 | 83 | 95 |
| 23 medium | 368 | 2.758 | 3.217 | +0.459 ± 0.127 | 218 | 236 |

The main change at two points was +3.73 percentage points with standard error 1.04. Each question has equal weight. Standard errors cluster paired differences by paper. Some papers contribute questions to both hard subsets. Only the two overall hard measures governed continuation. Overlapping windows and repeated checks limit statistical interpretation.

Hard answers grew from 55,838 to 66,162 tokens on average. The number reaching the 90,000-token limit rose from 274 to 439. Empty finals rose from 203 to 322. Two incorrect graph reductions and one questionable capped answer affected two questions. As an exploratory check, we excluded both questions and gave every capped answer zero. The gain remained +0.087 points and +2.94 percentage points reaching two. This check leaves the original grades and earlier training effects intact.

## What the model actually wrote

Qwen saw the question alone. The archive links point to the complete formatted input and response or to the original rubric decision. The excerpts show the final answers.

**A lower bound for learning from noisy labels.** The prompt required a construction “such that every proper learner” admits a hard distribution. A proper learner must return a classifier from the given class.

- The earlier answer began with “we must construct a domain” and “a proper learner”. It tried to show that this learner could not beat the comparator. The theorem requires positive excess error for every proper learner. The group earned 0, 0, 0, 1, 1, 0, 1, 1. [Earlier answer](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v3/raw/59ef002fb84ed3fe070fa54e035aa65232d963e470b92f80158736f24bdad5fe.tar?generation=1797761611774691) and [grade of 0/7](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v3/graded/502a8528fac40feadc463d1e74d168991d445acec7417d13289e3987a7c4c2bb.tar?generation=1797761624666321).
- The later answer used a target classifier whose labels flip with probability τ. It defined ρ as “the fraction of agreement”. A competing classifier errs with probability ρτ + (1 − ρ)(1 − τ). Subtracting τ gives (1 − ρ)(1 − 2τ). This calculation is valid. The proposed argument never forces enough disagreement with the required probability. The group earned 0, 0, 1, 2, 2, 2, 3, 2. [Later answer](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v3/raw/40129af7c1b19e76730d3c88ee87dfdf6514c6f83880d81f88f34ff808731cb5.tar?generation=1797782134088846) and [grade of 3/7](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v3/graded/57d0fc20160bdcdbc2626c148fe8bdea6d84820fcc67f2b1a3582f69a624189f.tar?generation=1797782165635968).

We sampled one of 14 previously selected hard questions with a rising count and a recent answer reaching two points. We sampled the later answer among qualifying responses and the earlier answer uniformly from the preceding window's last visit. The seed was 2026122050. This comparison illustrates how partial credit changed. It cannot estimate typical improvement.

**A rewarded strategy with a counterexample.** A weighted matching problem required a guarantee for “arbitrary nonnegative edge weights”. Qwen proposed “Backward Greedy” and accepted each available edge. Take edges {a, b} and {b, c} in that order. Assign weights 5 and 1, fractional values ½ each and bound 1. All fractional constraints hold. Reverse greedy takes the second edge and earns 1. The required weight is at least 3. The judge credited the ordering, suffix constraint and efficient implementation. It denied the main guarantee. The answer still had a positive training advantage of 1.06.

We sampled the [answer](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v3/raw/00fddd534dfd91dcdf505547fa8e2b72cdb82033d4fe46607275ba818a9c3539.tar?generation=1797786921406042) from the last batch's 25 answers reaching two points. Its [grade was 3/7](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v3/graded/4a8efed7c1cd2b877085eccda41e60a851d297319b24342b9874d77f04f619f7.tar?generation=1797787056555582). Three of the eight answers in its group earned that score. Across all hard training answers, 276 of 3,912 earned three points.

## Which answers contributed to training?

The run sampled 6,267 new answers to 174 questions from 159 papers. Of those, 6,232 formed 779 complete groups. The other 35 belonged to eight incomplete groups. We rejected 178 all-zero groups and 11 groups with at least seven scores of five or more. Each rejection advanced to a new draw. The optimizer consumed 563 of 590 retained groups and 13 buffered groups from the earlier run. We verified all 104 buffered grades against their original answers.

The model trained on 3,912 hard and 696 medium answers. Hard answers accounted for 246.7 million of 286.3 million response tokens. Within each group, higher rubric scores earned relative credit. A centered penalty of 0.05 discouraged hitting the cap. GPT-6 Luna used high reasoning effort and the same reference-guided prompt throughout. Individual rubric judgments can be wrong.

The [previous attempt](STRATEGY_RESUME_20261219.md) failed while scoring the reference model. This run tiled the output projection in blocks of 512 rows. It reduced the packing target to 65,536 tokens per GPU and kept longer answers intact. The optimizer still used 16 groups of eight. No validation paper or FOCS or STOC 2026 question entered training.

[Throughput figure](evidence/strategy_throughput_repair_20261220.pdf). The continuation used 468 newly generated hard groups with varied scores in 80.54 GPU-hours, or 5.81 per GPU-hour. The earlier mixed run used 150 in 80.74 GPU-hours, or 1.86. The counts include repeat visits. The 468 groups covered 123 distinct questions with varied scores, of which 91 reached two points. The question mix and batch settings differ between runs.

[Training diagnostics](evidence/strategy_diagnostics_repair_20261220.pdf). From update 16 to 51, estimated divergence from the reference grew from 1.37 to 8.27 thousandths of a nat per token. Policy lag stayed within three updates. The figures cover only the resumed allocation. The horizontal axis counts completed updates, including the first 15.

[Monitoring data and sensitivity checks](evidence/strategy_repair_review05_20261220.json) · [Final training audit](evidence/strategy_repair_terminal_20261220.json) · [Archive and accounting checks](evidence/strategy_repair_closure_20261220.json) · [Plot source](strategy_training_plots.py)

We verified all 36 optimizer updates against [W&B](https://forge.coreweave.com/wandb/geney/tcs-async-rl/runs/261220-075222-633-native). All three inference engines received identical changed weights after each update. The [training checkpoint](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v3/weights/c800bd9fb392134b3aa1de0d25a00e7f610b7d446ac8d3e1736ab3bb5c08e7d3.tar?generation=1797794340683544) and [results](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v3/results/d99fa7aa1669630a1c3d0005fa6e8a47cfcb59538e6e167745c195ac71f521c6.tar?generation=1797795165393410) passed full restores in that order. The [receipt index](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v3/graded/2d18cd5396366834ff6f6e06ff912ffb237b8622ce36e278d0d5d44b0d72f207.tar?generation=1797789721160590) links the generated answers with the original grades. The [job registry](jobs.jsonl) records the exact archive versions.
