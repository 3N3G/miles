# What the pilot trained on

The original Qwen3.5-4B saw 174 questions from 159 papers. All FOCS and STOC 2026 questions stayed excluded. The pool included 64 hard and 23 medium questions that had earned varied scores and reached 2/7 before. Another 87 hard questions were fresh. The model saw the question alone, with thinking enabled. Each visit sampled eight answers at temperature 1, unrestricted top-k and top-p 1. Each answer could use up to 90,000 output tokens.

GPT-6 Luna at high reasoning effort graded final answers against the labeled reference and a seven-point rubric. It saw neither model identity nor condition. The [judge checks](evidence/strategy_bedrock_checks_20261217.json) compared it with assistant labels. The model received within-group feedback from the raw scores and a centered 0.05 penalty for hitting the limit.

Of 2,936 answers, 2,896 formed 362 complete groups. The filter dropped 94 groups with eight zeros and two with at least seven scores of 5 or higher. Each rejection advanced to a fresh question. The filter kept 266 groups. Of those, 240 reached the optimizer before training stopped. A further 40 answers belonged to seven incomplete groups.

| Answers used for training | Groups | Questions | Mean score out of 7 | Zero | At least 5 | Hit the limit |
|---|---:|---:|---:|---:|---:|---:|
| Medium | 44 | 23 | 2.091 | 87/352 | 52/352 | 16/352 |
| Hard | 196 | 114 | 0.852 | 697/1,568 | 9/1,568 | 80/1,568 |
| Combined | 240 | 137 | 1.079 | 784/1,920 | 61/1,920 | 96/1,920 |

The scores above include only selected training answers. The overall mean before selection was 0.833/7. Of 94.67 million response tokens used in training, 76.38 million came from hard questions. A model that changes the mix of accepted questions can change this average without improving.

## Two sampled answers

The review sampled one nonempty final answer per difficulty from the last two updates. It used a fixed shuffle with seed 20261220. The initial review hid the judge score. Both totals matched the review. Two examples cannot establish grading accuracy. Excerpts follow.

- **Medium, shortest paths.** The question asked to compute “the entire vector” of distances when a subroutine could return “an explicit negative cycle”. The model wrote “it is likely that” the subroutine was “capable of finding *all* negative cycles”. It handled reachability and the cost of one call, earning 2/7. It left separate negative cycles and finite distances unresolved. Its tail bound also used the size of the whole graph instead of the smaller graph given to the subroutine.
- **Hard, public projects.** The question asked for a truthful allocation rule, including payments. The model proposed “Shapley-like payments” and “randomized exclusion”. It did not fix the payment rule or prove truthful reporting for each outcome of the random choice. It earned 0/7, as did 697 of 1,568 hard answers.

[Full formatted inputs, final answers and item decisions](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v1/results/f93bfac7cd82e7c55ecb983a7bd4c73076daf5c156bc015c2f2cc26dc1a75935.tar?generation=1797659519648371) are in the private results archive under the two difficulty labels in the terminal audit.

## Training speed and stability

The pilot used asynchronous reinforcement learning with 16 groups per update and up to 168 concurrent answers. The earlier run used 32 groups and 96 concurrent answers. Both used eight GPUs and a learning rate of 0.000001. The pilot used 193 hard groups with varied scores. Of these, 112 reached at least 2/7 across 71 distinct questions. The earlier mixed run used 150 varied hard strategy groups, of which 58 reached at least 2/7. These are observed rates for one run each. There is no estimate of variation across training seeds.

[Training diagnostics](evidence/strategy_diagnostics_20261219.pdf) show the 15 actual updates. The oldest samples lagged by at most three updates. Sampled Kullback–Leibler divergence from the reference policy reached about 0.00128 nats per token. Every update published changed weights to three matching inference engines. The archive failure left a synchronized checkpoint after the fifteenth update. It ended the planned 12-hour run after 3 hours 43 minutes and 58 seconds.

[Training measurements](evidence/strategy_terminal_20261219.json) · [Final archive receipts and comparison data](evidence/strategy_finalization_20261219.json) · [Figure source](strategy_training_plots.py) · [Weights & Biases metrics](https://forge.coreweave.com/wandb/geney/tcs-async-rl/runs/261218-235004-725-native)
