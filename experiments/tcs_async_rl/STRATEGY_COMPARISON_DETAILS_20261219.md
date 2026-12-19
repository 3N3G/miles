# What changed in the proof strategies?

The [matched comparison](STRATEGY_COMPARISON_20261219.md) found higher partial credit and no increase in central-step credit. A single training seed and rare central successes limit what this comparison can establish.

## What the model saw

The [pilot](STRATEGY_TRAINING_20261219.md) trained Qwen3.5-4B on 1,920 sampled answers to 137 questions from a 174-question pool. Of these answers, 352 were medium and 1,568 hard. One update used 16 retained groups of eight answers. The online filter skipped groups with eight exact zeros or at least seven scores of 5 or more. Training used the raw score and a centered 0.05 adjustment for capped answers.

In a sampled training example, Qwen had to find “the entire vector” of distances given a solver that could return one negative cycle. It wrote that “it is likely that” the solver could find “all” such cycles. Reachability and cost accounting earned 2/7. Two reachable branches can each contain a negative cycle. Finding one leaves the other unresolved. The [training details](STRATEGY_TRAINING_DETAILS_20261219.md) link the complete prompt, answer and decisions.

Evaluation used the original weights and the synchronized checkpoint from the interrupted run. Both models saw identical questions with thinking enabled. They used temperature 1, top-p 1, no top-k limit and a 90,000-token output cap. Sampling used seed 20261213. Inference was nondeterministic. The paired unit is the question. Two draws at the same position can use different random tokens.

GPT-6 Luna used high reasoning effort and a single labeled reference per answer. It saw no condition or generator label. The [previous calibration](evidence/strategy_bedrock_checks_20261217.json) matched 34 of 40 assistant totals on a separate sample. This does not establish accuracy on the current questions. Each evaluation retained all answers, including capped and empty ones. No grades changed.

## Validation on new papers

The primary analysis averaged all eight raw scores for each paper and subtracted its original mean from its trained mean. The [frozen plan](PLAN_STRATEGY_EFFICIENCY_20261213.md) specified 10,000 paired bootstrap draws over 64 papers, seed 20261213. The percentile interval measures variation across these papers. It omits variation across training runs and systematic judge error. Other comparisons are descriptive.

| Measure | Original | After 15 updates |
|---|---:|---:|
| Mean out of 7 | 0.2266 | 0.2695 |
| Total points across 512 answers | 116 | 138 |
| Points beyond each answer’s first | 24 | 25 |
| Questions with eight zeros | 36/64 | 28/64 |
| Central item credited | 3 answers on 2 papers | 2 answers on 1 paper |
| Reached the token cap | 15 | 13 |
| Empty final answers | 11 | 14 |
| Mean excluding capped answers | 0.221 | 0.275 |
| Mean output tokens including thinking | 44,232 | 48,260 |
| Mean final answer characters | 8,086 | 8,042 |

[Changes by paper](evidence/strategy_validation_changes_20261219.pdf) show 23 gains, 34 ties and seven losses. The interval on the mean crosses zero. Sampling used about 9% more output tokens after training. Final text stayed about as long. The three uncapped, empty validation answers after training lacked a closing thinking tag. All received zero. Uncapped scores include these answers.

The **largest increase** was on the question about conditioning independent sets to have exactly k vertices. Its mean rose from 0.375 to 1.000. In one pair the original identified conditioning and earned 0/7. The trained answer explicitly wrote the conditional probabilities and the needed bound on the sum of corrections. It earned 2/7. Both left the quantitative comparison unproved. None of the eight trained answers earned credit beyond the obstacle and setup.

The **largest decrease** was on finding 5-edge-connected components in linear time. The mean fell from 1.250 to 0.625. This question also produced the highest single validation score after training. That answer earned 4/7 for identifying the obstacles, refining the earlier partition and explaining correctness. It wrote “Assuming the provided endpoints allow reconstruction of the partition”. The input gave cut edges and sizes. Recovering the partition without repeatedly scanning nested sides was the missing algorithm.

Both trained answers with central credit came from the same Lipschitz testing question. Each earned 1/7 for a valid conditional claim. Disagreement with any total Lipschitz output bounds the original distance from below. Neither justified the necessary range reduction. Even central-item credit can coexist with an invalid overall strategy.

## Blinded proof review

The [panel](evidence/strategy_panels_20261213.json) fixed 16 validation questions before generation. Before reading the checkpoint scores, the reviewer continued that seeded random draw to choose one of eight positions per question. Both models used the same position. No capped or empty answer was replaced. The [selection record](evidence/strategy_after_startup_20261219.json) gives each index.

One assistant checked the central claims, selected arguments and bounds in two readings. The second reversed the question order and swapped the answers. The [judgments](evidence/strategy_blind_review_20261219.json) were committed before scores or model labels were opened. The same reader could recognize the answers. The readings check order sensitivity. They share the same reviewer.

All 16 pairs tied on failure to justify the central claim in both orders. The judge awarded zero central credit in all 32 answers. This sample contains no positive example for testing whether the judge recognizes a correct central step. Five answers earned some credit elsewhere, including both answers to the [rounding problem](STRATEGY_COMPARISON_20261219.md). The original got credit for identifying possible error accumulation and for a linear scan. The trained answer earned the scan point alone.

## Fitting on training-pool questions

The 16 hard questions came from 15 papers. Thirteen reached the optimizer twice, two once and one never. The unused question scored zero throughout. The planned comparison keeps it. Restricting to the 15 exposed questions gives 0.775 versus 0.942. Exposure depends on earlier filtering, so this subset is descriptive.

[Changes by question](evidence/strategy_fit_changes_20261219.pdf) show seven gains, four ties and five losses. The sparse-embedding question contributed 13 of the 20 net extra points. Its mean rose from 0.625 to 2.250. At the first answer position both models treated a superlinear row bound as effectively linear. The original earned 0/7. The trained answer earned 3/7 for cost accounting and the distortion guarantee. For every fixed $\gamma>0$, the ratio $d^{1+\gamma}/d=d^\gamma$ grows without bound. The required linear bound remains open in that answer.

For a separate illustration the reporting code used seed 20261214 to select one fitting answer position. The question asked how to combine three-dimensional solvers to find a fixed point. The original proposed a “product manner” of solving blocks. The trained answer proposed a “Block-wise Iterative Search”. Neither specified a valid way to handle coupled blocks. Both scored 0/7 on this twice-exposed question.

Across 128 fitting answers per model, the cap count rose from seven to nine. Empty finals rose from four to six. Mean output grew from 50,984 to 52,021 tokens. Excluding capped answers, scores rose from 0.760 to 0.941.

## All raw score counts

| Questions and model | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation, original | 420 | 72 | 16 | 4 | 0 | 0 | 0 | 0 |
| Validation, trained | 399 | 91 | 20 | 1 | 1 | 0 | 0 | 0 |
| Fitting, original | 66 | 43 | 10 | 7 | 1 | 1 | 0 | 0 |
| Fitting, trained | 62 | 32 | 22 | 11 | 1 | 0 | 0 | 0 |

## Examples and verification

The private [original archive](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-before-bedrock-v1/results/e4911d4277c163393d52dcb7ac40d86520e55130959f04a2eb674b9711f9d6d2.tar?generation=1797580690357691) and [trained archive](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-after-bedrock-v1/results/851e68133a793b1c9372d82886e78b116fd829de655363211b2382dec1a8ab59.tar?generation=1797665284483381) contain the formatted inputs, full outputs and judge decisions. The [original review archive](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-before-bedrock-v1/results/dcf729d0ee05b1fda67b8a2757d2e497af55e3f7d3d0c46e257b309505056aeb.tar?generation=1797581322231931) includes the earlier baseline examples. The [original index](evidence/strategy_before_receipts_20261218.jsonl) and [trained index](evidence/strategy_after_receipts_20261219.jsonl) link each raw answer and grade. Both stages were [read back again](evidence/strategy_sample_restores_20261219.json) for positions 417 (rounding), 535 (fixed point), 323 (independent sets), 153 (edge connectivity) and 560 (embedding). The last three illustrate extreme changes selected after scoring.

[Measurements and answer mapping](evidence/strategy_comparison_20261219.json) · [Original checks](evidence/strategy_before_20261218.json) · [Checkpoint checks](evidence/strategy_after_20261219.json) · [Analysis source](strategy_comparison.py) · [Plot source](strategy_comparison_plots.py)
