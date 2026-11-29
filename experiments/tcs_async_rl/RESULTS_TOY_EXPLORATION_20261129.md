# Toy reinforcement learning learns GSM8K; Countdown comparisons remain unresolved

The core training pipeline improved GSM8K development accuracy and overfit a small training subset. This exploration established no clear winner between group relative policy optimization (GRPO) and clipped importance sampling policy optimization (CISPO). Countdown learning remains unresolved because identical weights produced different greedy solve outcomes.

All rewards used exact checks. No paid language-model judge was used. Learning comparisons used one AMD MI350 GPU per allocation, with asynchronous scheduling and shared actor/inference hardware. These runs do not measure the speedup from separate training and rollout GPU pools.

The [64-question optimization control](RESULTS_TOY_GSM_OVERFIT_20261129.md) rose from 40/64 correct to 61/64 with GRPO and 62/64 with CISPO. Training and evaluation intentionally overlapped. This verifies optimization, not generalization.

The [three-seed GSM8K comparison](RESULTS_TOY_GSM_COMMON_REFERENCE_20261129.md) trained Qwen2.5-0.5B-Instruct for about 116 minutes per policy. A qualified common inference setup measured mean gains of 5.08 percentage points for GRPO and 4.95 for CISPO. CISPO minus GRPO was −0.13 points, with a 95% observed paired-seed interval of −4.30 to +3.52. One sampled correction restores a missed $100 internet bill: 1663 becomes 1563.

The [twelve-policy reducer comparison](RESULTS_TOY_GSM_REDUCERS_20261129.md) found token averaging ahead by 0.52 points for GRPO and 0.26 for CISPO. Both uncertainty intervals include zero. [Long versus short training](RESULTS_TOY_GSM_DURATION_20261129.md) also gave uncertain differences. [Setup screens](RESULTS_TOY_GSM_SCREENS_20261129.md) found degradation at learning rate 1e-5. Larger batches and regularization did not establish a better setting from one seed. Separate entropy, divergence, raw return and cap plots accompany the reports.

The [Countdown runs](RESULTS_TOY_COUNTDOWN_20261129.md) used Qwen3.5-4B, fresh solvable/impossible training data and verified arithmetic tools. Eight runs completed 171 updates on 10,944 answers. They compared solvable-only training, mixed training, a give-up tool and group standardization. The final numerical-reference check matched 92/96 full responses but changed one solve verdict. No learning comparison passed that measurement gate. On target 4295, one engine capped while another checked `94*46-(93-64)` successfully.

All 146 supplied Countdown evaluation pairs and the official GSM8K test remained free of model inference. Work used 45.19 physical GPU-hours, peaking at seven GPUs, within the approved limits. Checkpoints remain on AMD. Logs, configurations, full answers and audits have verified private Hugging Face copies. This toy evidence does not validate the TCS judge or 90k-token setup.

[Verified result index](evidence/toy_result_index_20261129.json) · [Compute accounting](evidence/toy_compute_final_20261129.json) · [W&B](https://forge.coreweave.com/wandb/geney/tcs-async-rl)
