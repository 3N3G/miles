# Reserve enough inference time for the frozen protected comparison

The protected set has86 solvable and60 impossible questions. Development has96 solvable and32 impossible questions. Impossible trajectories usually consume all16384 response tokens. Therefore, the protected evaluation costs more than its question-count ratio suggests.

The first five completed development measurements took42–54 minutes each. Their task-type token means predict25–29% more generated tokens for each protected job, including the unchanged32 control answers. Scaling observed elapsed time by this token ratio gives estimates of55–68 minutes. These are throughput estimates, not protected model results. They do not establish the difficulty of protected solvable questions.

Under the standing authorization to repair inference budgets, reserve75 minutes for each of the six planned protected evaluations. Submit only after all30 development measurements finish and the development-only selection is frozen. Use the existing submission helper with seconds=4500, then supervise the already submitted jobs with the existing controller. Keep the40GPU-hour ceiling, eight simultaneous physical GPUs, and recorded authorization deadline. Thirty one-hour development jobs, the one-hour reference diagnostic and six75-minute protected jobs total38.5GPU-hours at their full requested limits. The submission helper still checks actual terminal usage plus full outstanding reservations before each submission.

This changes only the scheduler time allowance for future protected jobs. Preserve all used configurations and submissions. Keep the pinned models, exact source parameters, data, split, prompts, reward, sampler, seeds, token limits, controls, metrics and selection rule from[the comparison plan](PLAN_COUNTDOWN_SAMPLED_COMPARISON_20261130.md). No new model inference on protected questions has started.

The five measurements and calculation are in[evidence/countdown_protected_token_budget_20261130.json](evidence/countdown_protected_token_budget_20261130.json). The same CPU audit confirms that neither worked-example task occurs among the128 development questions.
