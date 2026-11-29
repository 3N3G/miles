# Countdown solve-signal check

Qwen3.5-4B solved39/64 fresh development puzzles before training. All39 accepted expressions passed a second arithmetic implementation and matched the model's actual tool actions. This establishes usable solve rewards, not a learning improvement.

The pinned thinking policy received two positive worked examples. It had to select exactly four of ten numbers, use each once, and keep every intermediate result a positive integer. It could call an exact arithmetic checker up to40 times. Sampling used temperature1 with full support. Each turn allowed8192 output tokens, within a16384-token trajectory and32768-token context. One MI350 GPU completed initialization and all inference in7 minutes54 seconds. No optimizer update or paid judge call occurred.

|Difficulty, defined by solving four-number subsets|Solved|
|---|---:|
|Easy|16/16|
|4–7 subsets|12/16|
|2–3 subsets|7/16|
|One subset|4/16|

For target2128 and cards[2,15,20,33,37,38,45,47,64,76], the model submitted `76 * (38 - 20 / 2)`. Each step is legal and reaches2128. A random failure on target4400 submitted `(89 - 1) * 50`, using unavailable cards. It later tried a legal expression worth263 and exhausted its token budget.

Overall,25/64 trajectories capped. Mean length was6827 tokens, including tool observations. This is one stochastic answer per selected question. Small band counts and one generation seed limit precision. The earlier3B probes used different prompts and budgets, so these results do not isolate a model-size effect. All five supplied evaluation files remained unused for model inference.

A separate four-update qualifier now tests backward computation and saved weights. A budget probe tests longer uninterrupted thinking without increasing total tokens. [Verified source traces](https://huggingface.co/datasets/3N3G/internalization-runs/tree/cdaf1c6deb7167048d64921b352c4a9a66c8cd84/miles/toy-cd-qwen35-4b-probe-v2) · [Independent arithmetic and raw examples](https://huggingface.co/datasets/3N3G/internalization-runs/tree/b7ec94af9174554cfd38f2cf5030663f549564ac/miles/toy-countdown-4b-validation-audit-v1) · [Training plan](PLAN_TOY_COUNTDOWN_QWEN35_TRAINING_20261129.md)
