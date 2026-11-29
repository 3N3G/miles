# Guide checks for the toy exploration

These checks guide diagnostics. They do not establish the cause of a flat curve.

The [TRL asynchronous GRPO guide](https://huggingface.co/docs/trl/async_grpo_trainer) distinguishes constant groups at high reward from constant groups at low reward. It recommends reading caps, duplicate trajectories and entropy together. Our summaries separate shaped-reward variation from terminal-outcome variation. New logging also counts duplicate assistant trajectories within each prompt group. The first queued software qualifications use their older frozen loggers.

The [TRL GRPO guide](https://huggingface.co/docs/trl/grpo_trainer) describes biases from per-response loss averaging and per-group reward scaling. The native baseline uses both. In Countdown, scaling a small invalid-call cost difference to unit group variance could give it as much gradient scale as a solving difference. That is an inference from the objective, not a measured failure. Native follow-up switches are `--disable-grpo-std-normalization` and `--calculate-per-token-loss`. Test these separately after the matched baseline, preserving seeds, batches and rewards. The latter sums active tokens and delegates global token normalization to Megatron.

The [NeMo-RL CISPO description](https://docs.nvidia.com/nemo/rl/nightly/about/algorithms/cispo.html) and [verl implementation](https://verl.readthedocs.io/en/latest/_modules/verl/trainer/ppo/core_algos.html) clip a detached importance weight. Our implementation has that form. Both proposed losses use actual rollout probabilities and full sampling support. With current and rollout policies equal, their initial gradients should be similar. A large difference needs inspection of policy mismatch, clipping and weight age.

The source audit found that native loss reduction masks tool observations, and masks the CISPO log probability before multiplication. An allocation-side preflight still must compare native tool appending with a complete chat-template tokenization. CPU tests alone do not prove that the distributed training path works.
