# Guide checks for the toy exploration

These checks guide diagnostics. They do not establish the cause of a flat curve.

The [TRL asynchronous GRPO guide](https://huggingface.co/docs/trl/async_grpo_trainer) distinguishes constant groups at high reward from constant groups at low reward. It recommends reading caps, duplicate trajectories and entropy together. Our summaries separate shaped-reward variation from terminal-outcome variation. New logging also counts duplicate assistant trajectories within each prompt group. The first queued software qualifications use their older frozen loggers.

The [TRL GRPO guide](https://huggingface.co/docs/trl/grpo_trainer) describes biases from per-response loss averaging and per-group reward scaling. The native baseline uses both. In Countdown, scaling a small invalid-call cost difference to unit group variance could give it as much gradient scale as a solving difference. That is an inference from the objective, not a measured failure. Native follow-up switches are `--disable-grpo-std-normalization` and `--calculate-per-token-loss`. Test these separately after the matched baseline, preserving seeds, batches and rewards. The latter sums active tokens and delegates global token normalization to Megatron.

The [NeMo-RL CISPO description](https://docs.nvidia.com/nemo/rl/nightly/about/algorithms/cispo.html) and [verl implementation](https://verl.readthedocs.io/en/latest/_modules/verl/trainer/ppo/core_algos.html) clip a detached importance weight. Our implementation has that form. Both proposed losses use actual rollout probabilities and full sampling support. With current and rollout policies equal, their initial gradients should be similar. A large difference needs inspection of policy mismatch, clipping and weight age.

The source audit found that native loss reduction masks tool observations, and masks the CISPO log probability before multiplication. An allocation-side preflight still must compare native tool appending with a complete chat-template tokenization. CPU tests alone do not prove that the distributed training path works.

## Inference repeatability

The [SGLang deterministic-inference guide](https://docs.sglang.io/docs/advanced_features/deterministic_inference) explains why greedy generation can change with batch shape and floating-point reduction order. Triton is a supported deterministic attention backend. This general explanation does not establish which operation caused our measured variation.

[Official issue47213](https://github.com/sgl-project/sglang/issues/47213) separately reports Qwen3.5 prefix-cache dependence despite deterministic inference. The [proposed fix47580](https://github.com/sgl-project/sglang/pull/47580) prevents decode-produced recurrent states from replacing reusable prefill checkpoints. It was still open when inspected. Its discussion identifies implementation errors, so we did not apply its patch. Our pinned container's `schedule_batch.py` decode checkpoint block also lacks the proposed deterministic-mode guard. This is a candidate mechanism, not a demonstrated cause on our AMD hardware.

The frozen measurement-repair probes instead disable radix caching, enable deterministic Triton inference and request FP32 projection. Their predeclared repeatability gate is in [the repair plan](PLAN_TOY_COUNTDOWN_REPEATABILITY_REPAIR_20261129.md). A combined repair cannot identify which flag mattered. The0.5B GSM model lacks Qwen3.5's recurrent attention, so its AITER variation must not be attributed to this recurrent-state issue without separate evidence.
