# Group8 training parser repair

Job 586577 failed after 57 seconds in native argument validation.
It generated no answer, performed no optimizer update and saved no checkpoint.
The exact error was `AttributeError: 'Namespace' object has no attribute 'use_critic'`.
The `save_on_rollout_failure` guard read that derived field before its authoritative assignment.
The inference-only baseline did not enable this save guard, so its parser check passed.

Move the existing guard immediately after the existing `use_critic` assignment.
Keep one assignment, the same assertions and the same actor-only restriction.
Do not change model weights, data, sampling, judge, reward, optimizer or training hyperparameters.
The original v2 configuration and failed run stay preserved.

The new regression executes both real statements in their original parser order against a fresh namespace.
It reproduces the old AttributeError, accepts GRPO after the fix, and still rejects PPO actor/critic training.
All 42 focused checkpoint, rubric and screen checks pass on the VM.

Before resubmission, run a parser-only Slurm diagnostic on AMD `devel`, four CPUs and ten minutes.
The cached ROCm image runs the existing native-config CPU checks and the full training argument parser.
It starts neither Ray nor a model, performs no optimization and makes no judge call.
The diagnostic uses [argument_check_group8_v1.json](argument_check_group8_v1.json) and
[rl_group8_parser_check_v1.json](rl_group8_parser_check_v1.json).
The latter differs from the replacement only in output paths and diagnostic metadata.
Verify native batch 256, 32 problem draws, eight answers, original load/ref-load,
thinking, full-support sampling, `use_critic=False`, failure saving enabled and 10,000 requested rollout updates.

After validation, submit [rl_easy_medium_group8_v3.json](rl_easy_medium_group8_v3.json).
It preserves the approved 12-hour run on eight MI350 GPUs and starts from original weights.
The completed 384-answer baseline remains valid because this repair changes only argument-validation order.
Transfer the exact closed new-experiment budget and cache after all failed-run helpers have closed.
Use the verified managed-service PATH. Record every submission and monitor through final saving and archival.

Authorization: the approved experiment and fresh compute budget cover its diagnostic repair and replacement.
Results: devel job586768 completed in177 seconds with exit0. Both native-config tests passed.
The full native parser passed with batch256,32 draws,eight answers,p1/k−1/T1,thinking enabled,
original load/ref-load,use_critic=False,failure saving enabled and10000 requested rollouts.
No model, Ray cluster, solver generation, judge call or optimizer update occurred.
See[evidence](evidence/group8_parser_validation_20261203.json). Batch256 training memory remains unverified.
The unchanged v3 replacement was submitted as job586789 at10:37:25UTC.
The first monitor start rejected a raw snapshot because its contract expects resolved container metadata.
The raw snapshot is preserved. Existing `load_configs` now supplies the resolved snapshot, matching `auto_rl`.
No submitted configuration changed. Managed monitoring and all three helpers are healthy while queued.
See [monitor repair evidence](evidence/group8_training_monitor_input_repair_20261203.json).
