# Qwen3.5-4B earned more partial credit on repeated proof questions

**The mean score on 151 hard training questions rose from 0.661 to 0.776 out of seven.** The paired gain was 0.116 points, with a standard error of 0.028 across 138 papers. Only 24 of 2,416 later answers earned at least five points.

We resumed reinforcement learning after [15 updates](STRATEGY_TRAINING_20261219.md) and completed 36 more. Qwen saw a question and generated eight answers per visit. GPT-6 Luna graded each final answer against a hidden reference and rubric. We compared two complete passes with the next two, including answers rejected for training.

The fraction earning at least two points rose from **16.5% to 20.2%**. It rose on 47 questions, fell on 23 and stayed equal on 81. The 64 hard questions chosen for prior partial success accounted for 78 of the 90 extra answers reaching two points.

One question asked for a lower bound covering “every proper learner.” An earlier answer proposed constructing “a proper learner” that fails, earning **0/7**. A later answer earned **3/7**. It showed how label noise turns disagreement with the best classifier into extra errors. It still failed to show why every learner must make those errors. We sampled this example among questions with rising scores.

The training signal cleared the rule for continuing. These repeated checks cover one training trajectory. **Transfer remains unknown for the resumed model.** The [earlier validation comparison](STRATEGY_COMPARISON_20261219.md) applies only to the first 15 updates.

[Full examples, counterexample, filters and training diagnostics](STRATEGY_REPAIR_DETAILS_20261220.md)
