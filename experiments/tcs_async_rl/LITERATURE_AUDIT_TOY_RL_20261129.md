# Primary-source checks for the toy RL pipeline

This audit separates published mechanisms from observations in this codebase. It does not establish that another paper's full recipe will improve these small runs.

|Published issue|What this pipeline measures or changes|
|---|---|
|Constant-reward groups give zero relative advantages. DAPO oversamples groups with mixed outcomes.|The64-question audit found a salary problem with0/752 GRPO training successes and0/728 CISPO successes. Both had zero varied groups for that problem. Training exposure was nearly uniform. No dynamic group filter is enabled. [DAPO, Section3.2](https://arxiv.org/html/2503.14476v2#S3.SS2)|
|Per-question standardization changes the relative weight of questions. Dr.GRPO studies this and response-length weighting.|Our shaped Countdown costs were amplified51–174 times in five cost-only groups. Main conditions retain group mean subtraction and disable standard-deviation division. The prepared controls restore it. We leave response-length weighting unchanged, so this is not the complete Dr.GRPO recipe. [Analysis, Sections3.1–3.2](https://arxiv.org/html/2503.20783v2#S3.SS1)|
|The M1 CISPO recipe combines clipped, detached importance weights with token-level loss aggregation.|Native CISPO clips the detached weight correctly. Our matched comparisons currently use per-response mean losses for both methods. They isolate that clipping choice, rather than reproduce the complete M1 recipe. The native token-average option remains an unrun alternative. [M1, Section3.1](https://arxiv.org/html/2506.13585v1#S3.SS1)|
|M1's hybrid model needed an output-head precision repair for probability agreement.|This fork has both training-side FP32 logits and SGLang FP32 inference projection. The paired4B software qualification is prepared separately. The unchunked entropy OOM has its own memory repair. [M1, Section3.2](https://arxiv.org/html/2506.13585v1#S3.SS2)|
|DAPO treats caps, length and entropy as separate diagnostics.|We log all three, plus exact solve rate and correct/false give-up. All25 capped4B probe outputs were checked for ignored legal actions. None contained one. Shaped return alone is not our success metric. [DAPO, Sections3.4 and4.3](https://arxiv.org/html/2503.14476v2#S3.SS4)|

The native loss is in miles/backends/training_utils/loss/hub/math_utils.py. Group normalization is in miles/ray/rollout/train_data_conversion.py. The training projection mode is in miles/backends/megatron_utils/lm_head.py. Its weights stay BF16 in the proposed FP32 mode. Full validated arguments and both expected/production prompts are retained per run.

The W&B return/train panel uses the unnormalized episode reward. Native rollout/rewards is centered within question groups and is expected to average near zero. It is not a learning curve. The Countdown section separately reports solvable success and terminal-varied groups, which distinguish actual solve signal from search-cost differences.
