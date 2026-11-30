# Sampled Countdown completion operations

The scientific protocol is in PLAN_COUNTDOWN_SAMPLED_COMPARISON_20261130.md.
The disk-reserve repair is in PLAN_COUNTDOWN_SAMPLED_DISK_REPAIR_20261130.md.
These zero-update jobs share one40GPU-hour budget across countdown_sampled_20261130.authorization.json and countdown_sampled_queue_extension_20261130.authorization.json. The latter extends only the calendar deadline. See PLAN_COUNTDOWN_QUEUE_WINDOW_REPAIR_20261130.md.
The active job manifest is countdown_sampled_jobs_20261130_v5.json. It preserves v4, adds scheduler headroom for two unstarted mixed-CISPO starts, and replaces their affected unstarted descendant. The global counter and serial dependencies enforce eight simultaneous physical GPUs. Preserve the earlier queue and reference-repair plans as history.

Eight v2 jobs were submitted:578430–578437. Live state comes from Slurm, not this note.
Eight unstarted v1 reservations were canceled for the disk-reserve repair. Preserve their metadata and archive it.
The manifest also declares one independent Transformers/SGLang fixed-prefix diagnostic.
Every remaining submission/finalization is serialized by countdown_sampled_supervise.py.
Stop that VM controller before manually editing or committing shared files. Restart afterward.
A pause file at RUNS/countdown-sampled-supervisor.pause stops new work at the next cycle boundary.
Foreground diagnosis still owns every failure. The controller stops on failed jobs, stale monitors or monitor errors.

VM staging is bounded to16MiB with a1GiB reserve. Source traces remain on AMD and private HF.
Only evict a local file after its exact SHA and size match immutable HF readback evidence.
Keep all eight original Countdown policy checksum-event files for restored-parameter verification.
AMD cleanup removed only terminal original-study Ray and isolated compiler caches. No model or checkpoint was deleted.
Shared AMD storage can change while other jobs run. New inference-only jobs require16GiB free.

Use python -m experiments.tcs_async_rl.countdown_sampled_supervise --manifest experiments/tcs_async_rl/countdown_sampled_jobs_20261130_v5.json.
Once all development jobs finalize, run countdown_sampled_analysis on all30 development directories.
Freeze development analysis and policy selection before preparing the six protected jobs.
Submit those six protected jobs with two-hour limits and the queue-extension authorization under PLAN_COUNTDOWN_QUEUE_WINDOW_REPAIR_20261130.md. This supersedes the unused75-minute allowance. Set walltime_seconds=7200 in the future protected manifest. Keep the three-start selection rule and inputs fixed.
Use PLAN_COUNTDOWN_PROTECTED_SEED_RANGE_20261130.md for protected preparation. Its separate primary seed range is chosen automatically after selection validation. Development inputs and replay-control seeds stay unchanged.
Protected inference has not run as of initial submission. Its tasks remain excluded from training and development.

At 16:55 UTC on November 30, inspect every still-PENDING entry using the original calendar authorization. A one-hour reservation must start before 17:03:32 UTC to fit that original window. Replace unstarted entries under the extended calendar before this can fail. Preserve running jobs. Revalidate session comments, archive every canceled reservation, keep input/config hashes except calendar identity, and publish a new manifest. Replacement roots may wait behind the global eight-GPU reservation counter. Never modify a frozen submitted file.

Read the uniform examples, corrections, regressions and give-ups. Publish separate evaluation metrics to W&B.
Finish with exact archive readback, compute ledger and standalone results report. One training seed limits conclusions.

Scheduling correction: evidence/countdown_queue_priority_observation_20261130.json shows blocked descendants do not accrue age priority here. The chains enforce the cap and remove submission gaps. An earlier start is not guaranteed. Preserve the original scheduling plan as history.

W&B publication must include Pillow: uv run --no-project --with wandb==0.31.0 --with pillow==13.0.0 python -m experiments.tcs_async_rl.countdown_sampled_wandb --directory RUN_DIR --name RUN_ID. Add --interim only for a labeled first-start snapshot. If publication was interrupted after rows were sent, use --recover-publication. The publisher validates the saved analysis hash and existing history, skips delivered blocks, attaches images/configs, finishes, then checks every history scalar and summary scalar. It rejects duplicate coordinates and inconsistent rows.
