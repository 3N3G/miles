# Toy exploration operations

This is an operational handoff. Live scheduler checks override this snapshot. The job registry and immutable per-run configurations own submission facts.

## Authorization and ownership

Continue the user's autonomous twelve-hour exploration through2026-11-29T20:22:26Z,15:22 Eastern. At most eight of this session's physical AMD GPUs may run simultaneously. The submit helper conservatively counts queued reservations too. No paid judges. No agents were delegated. Session01a1ed24-1032-7731-910b-824f484f5f71 owns this work on the VM, original directory/home/ubuntu/miles. Reuse workstream tcs-async-rl-recon. Do not touch other projects' jobs, even jobs belonging to geney.

Before mutation, read the current workstream revision. Use workstate and rl_job_state.record. Keep STATUS.md generated. Commit and push logical changes. Finish pending submission/finalization helpers before another Git mutation. They commit and push their own registry changes.

## Completed evidence

[The six-seed GSM8K report](RESULTS_TOY_GSM_FIRST_SEEDS_20261129.md) stands alone. All six trials have source trace coverage, checkpoint inventories, complete W&B scalar readbacks and verified HF snapshots. Mean gains are5.47pp GRPO and6.51pp CISPO. Neither is an established winner. The analysis and four plots are in private HF commit efcf01f4094a9614c79d3fa343abef713cd11038 under miles/toy-gsm-first-seeds-analysis-v1. The paired gain plot uses problem-bootstrap95% intervals. Seed-bootstrap intervals resample only three observed seeds.

All initial engine parameter digests match. Baseline greedy correctness still differs12–25/256 between run pairs. [The reproducibility plan](PLAN_TOY_GSM_REPRODUCIBILITY_20261129.md) qualifies deterministic inference with Triton attention. Preserve the existing results and describe this uncertainty.

The initial one-GPU GSM software qualifier completed four updates and is finalized. MI300 failed basic Torch kernels in both library modes. Do not submit MI300 learning jobs on the existing image. Flame host keys remain unverified. No key was changed.

Countdown qualifier v3 completed four updates but solved zero problems. The first prompt produced only invalid calls in greedy evaluation. A fresh demonstration improved legal calls, but qualifier v4 still solved0/32 solvable screen questions. It then failed before training at an unexpected assistant-stop token. Its full raw failure archive is6ae47b947813a3816f6291f7647f3b6df4c916b6. The exact offending token was not recorded, so alternate EOS was a repair hypothesis. The adapter now preserves alternate end-of-text EOS, then inserts a masked canonical turn boundary. The native preflight checks both forms. Unknown suffixes now appear in exceptions.

The first3B qualifier failed before inference after49 seconds because parser validation still used0.5B dimensions. The downloaded model is present. The wrapper now derives the declared model type once for preflight and execution. The unchanged-input repair is v2. The failed-run archive is b6a2ba61105e7c34948b0009156e0b7915787684.

## Submitted follow-ups as of10:28 UTC

| Job | Run | Scope |
|---|---|---|
|574980|toy-gsm-grpo-lr1e5-s1701-v1|30-minute higher-rate screen|
|574981|toy-gsm-cispo-lr1e5-s1701-v1|Matched higher-rate screen|
|575080|toy-cd-qualification-v5|Four-update0.5B stop-boundary repair|
|575107|toy-gsm-deterministic-s1701-v1|20-minute numerical reproducibility qualification|
|575109|toy-gsm-deterministic-s1702-v1|Second-seed reproducibility qualification|
|575180|toy-gsm-grpo-long-s1701-v1|Two-hour original-rate duration screen|
|575181|toy-gsm-cispo-long-s1701-v1|Matched duration screen|
|575193|toy-cd-3b-qualification-v2|40-minute corrected-dimension qualifier|

These are eight reservations. Main Countdown conditions have not launched. At update20 the higher-rate GRPO screen dropped from66.4% to57.0%. Gradients remained finite, entropy increased rather than collapsed, and reference divergence grew. Keep watching the bounded trial. Its three random raw answers include a genuine reasoning error, with correct numeric grading. Do not infer the endpoint yet.

Countdown3B is Qwen/Qwen2.5-3B-Instruct@aa8e72537993ba99e69dfaafa59ed015b17504d1. The wrapper selects scripts/models/qwen2.5-3B.py through the declared model field. The original GSM model remains pinned0.5B. Each trial starts fresh. Large-model qualification is not a controlled model comparison.

## Runtime and finalization

VM run root:/home/ubuntu/.cache/miles/tcs-async-rl/runs. AMD work root:/work1/aviralkumar/geney/tcs-async-rl. Main cluster clone:/work1/aviralkumar/geney/miles-ian. Detached frozen checkouts and submitted inputs belong to individual runs. Models and images stay on AMD.

toy_submit stages through toy_prepare_run, checks the eight-reservation/deadline limits, records submissions immediately and launches the observer. Use explicit arm reference or cispo. Default dependency is successful qualifier574147. Each host wrapper also clamps the save timer to the absolute deadline. Submitted configurations are immutable.

The observer is gsm8k_watch. Its shared lock now covers bounded staging and verified raw-trace eviction only. W&B uses its own per-run writer lock. A slow history index must not block other runs or retain trace batches. Both rollout_data and evaluations portable gzip files are staged. Terminal completion requires every remote trace to drain. The archiver keeps an immutable per-file SHA256 index before eviction. Earlier premature completion markers were preserved and replaced after draining.

The bounded copy owner retains1GiB VM free, with64MiB batches or one larger atomic file. The observer prechecks reserve plus one batch. Legacy unbounded behavior keeps its original2GiB guard. VM free space was about2GiB. Do not accumulate unbounded copies. Do not delete other projects' files. Earlier cold-copy evictions have immutable verification proofs.

When the observer writes monitor-complete.json with zero remaining traces, run python3 -m experiments.tcs_async_rl.toy_finalize --directory RUN. This rechecks actual scheduler state, source checkpoint boundary and every remote trace's verified archive coverage. It reads every native W&B scalar, computes paired statistics, uploads a frozen snapshot, writes evidence/toy_trials/RUN.json and records completion. It does not reload the checkpoint. A failed allocation needs a separate failure diagnosis and verified archive, not this successful-run finalizer.

W&B readback must use uv run --no-project --with wandb==0.31.0 python. The repo's minimal .venv does not provide a real wandb.Api. Do not use a second SDK version or read credentials. Retry indexing without resending acknowledged rows. Source training remains distinct from reporting failures.

archive_snapshot excludes its mutable verification receipts. Use it for final snapshots. archive_chunks verifies then evicts raw portable copies. Run artifacts go to3N3G/internalization-runs, miles/RUN. Checkpoints are not uploaded. Final HF commits include previously uploaded trace paths, and the archive index links their original immutable verification receipts.

## Next decisions within the approved exploration

First require a working Countdown adapter and inspect stochastic successful solves. Improved invalid-call cost alone is not solving. If3B has usable signal, measure tool/evaluation throughput before choosing main condition time limits. Compare solvable/check-only, mixed/check-only, and identical mixed/check-plus-give-up inputs with matched losses. All protected Countdown files remain unused for inference so far. Select only on fresh development data, then evaluate protected data once.

AMD work filesystem had398GiB free at10:26 UTC. A3B distributed optimizer checkpoint may be about43GB. The existing retention hook keeps one completed checkpoint, with two during saving. Six full-state conditions can approach the remaining space. Plan checkpoint intervals and concurrent save peaks before main submissions. Preserve existing final checkpoints. Do not treat filesystem-wide free space as an unchanged guarantee.

Continue foreground supervision through terminal state, checkpoint inspection, W&B and HF verification. A queued job or background observer alone does not finish the task. At the absolute deadline, prevent our queued jobs from starting and keep all work within the approved window. Never cancel foreign jobs. Produce the final report with uncertainty, raw examples, plots, total compute, failures and retained limitations.
