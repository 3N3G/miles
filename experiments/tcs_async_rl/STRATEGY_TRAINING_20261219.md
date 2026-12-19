# Faster feedback on proof strategies

Qwen3.5-4B trained on **6.46 hard proof-strategy groups with varied scores per GPU-hour**. The [earlier mixed run](MEDIUM_HARD_GROUP8_RUN_20261209.md) reached 1.86. Each group contained eight answers to one question. Different scores within a group let training favor some answers over others.

The 3.48× rate counts repeat visits. The pilot covered 114 distinct hard questions in 29.86 GPU-hours. The earlier run covered 150 with varied scores in 80.74 GPU-hours. On distinct questions, the rates were 3.82 versus 1.86. The pilot changed the question mix, concurrency and batch size together. Each ran once.

[Groups over GPU-hours](evidence/strategy_throughput_20261219.pdf) shows when groups contributed to published updates. Both curves include startup and shutdown time.

**What earned credit?** A medium question asked for “the entire vector” of shortest distances. The solver could return one negative cycle. Qwen argued that “it is likely that” the solver could find *all* negative cycles. Two separate reachable branches can each contain a cycle. Finding one leaves the second branch unresolved. The answer earned **2/7** for reachability and runtime accounting. Of 352 medium training answers, 64 earned two points.

The model trained on 1,568 hard answers. Only nine scored at least 5/7. An archive error stopped training after 15 updates. The [matched evaluation plan](PLAN_STRATEGY_EFFICIENCY_20261213.md) compares the saved model with the [original model](STRATEGY_BASELINE_20261218.md) on 64 separate validation papers. Training scores alone cannot establish transfer.

[Training details and sampled answers](STRATEGY_TRAINING_DETAILS_20261219.md)
