# Sampled Countdown completion operations

The scientific protocol is in PLAN_COUNTDOWN_SAMPLED_COMPARISON_20261130.md.
The disk-reserve repair is in PLAN_COUNTDOWN_SAMPLED_DISK_REPAIR_20261130.md.
These zero-update jobs share one40GPU-hour budget across countdown_sampled_20261130.authorization.json and countdown_sampled_queue_extension_20261130.authorization.json. The latter extends only the calendar deadline. See PLAN_COUNTDOWN_QUEUE_WINDOW_REPAIR_20261130.md.
The study is complete. All36 sampled-evaluation jobs and the independent reference diagnostic passed their checks. All51 reservations are terminal, including14 failed or retired reservations. See RESULTS_COUNTDOWN_SAMPLED_20261130.md and the linked immutable evidence.
Development used countdown_sampled_jobs_20261130_v5.json. Protected inference used countdown_sampled_protected_jobs_20261130_v1.json. Preserve every manifest and repair plan. The supervisor's legacy development list is a generic queue. Each configuration declares its actual evaluation cohort.

Eight v2 jobs were submitted:578430–578437. Live state comes from Slurm, not this note.
Eight unstarted v1 reservations were canceled for the disk-reserve repair. Preserve their metadata and archive it.
The manifest also declares one independent Transformers/SGLang fixed-prefix diagnostic.
Every submission/finalization was serialized by countdown_sampled_supervise.py. The controller exited after the final protected archive passed verification.
Stop that VM controller before manually editing or committing shared files. Restart afterward.
A pause file at RUNS/countdown-sampled-supervisor.pause stops new work at the next cycle boundary.
Foreground diagnosis still owns every failure. The controller stops on failed jobs, stale monitors or monitor errors.

VM staging is bounded to16MiB with a1GiB reserve. Source traces remain on AMD and private HF.
Only evict a local file after its exact SHA and size match immutable HF readback evidence.
Keep all eight original Countdown policy checksum-event files for restored-parameter verification.
AMD cleanup removed only terminal original-study Ray and isolated compiler caches. No model or checkpoint was deleted.
Shared AMD storage can change while other jobs run. New inference-only jobs require16GiB free.

Historical supervisor command: python -m experiments.tcs_async_rl.countdown_sampled_supervise --manifest experiments/tcs_async_rl/countdown_sampled_protected_jobs_20261130_v1.json.
All30 development directories passed countdown_sampled_analysis. See evidence/countdown_sampled_development_complete_20261130.json for verified HF and W&B receipts.
The analysis and selection are frozen in countdown_sampled_selected_20261130_v1.json. Solvable-only GRPO had the highest observed development sampled solve rate. No new training follows selection.
The six protected jobs used two-hour limits and the queue-extension authorization under PLAN_COUNTDOWN_QUEUE_WINDOW_REPAIR_20261130.md. That superseded the unused75-minute allowance. No new optimization followed selection.
Use PLAN_COUNTDOWN_PROTECTED_SEED_RANGE_20261130.md for protected preparation. Its separate primary seed range is chosen automatically after selection validation. Development inputs and replay-control seeds stay unchanged.
Protected inputs were staged after frozen development selection. The146 protected pairs remain excluded from training and development.

Every original-calendar development reservation is now terminal. None remains pending for the16:55UTC calendar check. All protected jobs use the shared-budget calendar extension.

The final report links both verified W&B publications, the complete compute ledger and all archive readbacks. Uniform successful examples and conditional corrections, regressions and give-ups were reviewed. See the methods for the exact review scope. One training seed limits conclusions.

Scheduling correction: evidence/countdown_queue_priority_observation_20261130.json shows blocked descendants do not accrue age priority here. The chains enforce the cap and remove submission gaps. An earlier start is not guaranteed. Preserve the original scheduling plan as history.

W&B publication must include Pillow: uv run --no-project --with wandb==0.31.0 --with pillow==13.0.0 python -m experiments.tcs_async_rl.countdown_sampled_wandb --directory RUN_DIR --name RUN_ID. Add --interim only for a labeled first-start snapshot. If publication was interrupted after rows were sent, use --recover-publication. The publisher validates the saved analysis hash and existing history, skips delivered blocks, attaches images/configs, finishes, then checks every history scalar and summary scalar. It rejects duplicate coordinates and inconsistent rows.
