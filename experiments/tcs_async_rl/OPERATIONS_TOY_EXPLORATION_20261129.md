# Toy exploration operations

This is an operational handoff. Live scheduler checks override this snapshot. The job registry and immutable per-run configurations own submission facts.

**Scheduling:** all three temporary holds were released after both diagnostics started. [toy_queue_priority_20261129.json](toy_queue_priority_20261129.json) records the completed action. Keep the original20:22:26 UTC deadline.

## Live handoff at17:07 UTC

Deadline20:22:26 UTC. All six main Countdown trainings ended cleanly after guarded safe saves: solvable GRPO/CISPO25/25 updates, mixed GRPO/CISPO20/20, mixed/give-up GRPO/CISPO18/19. The first two are fully finalized. The other four still require toy_finalize, W&B readback, independent arithmetic and verified HF snapshots. Old configurations remain unchanged. The source training allocations ended around106–112 minutes, including evaluation and saving. See PLAN_TOY_FINALIZATION_MARGIN_REPAIR_20261129.md. New std controls use the measured1200second reserve.

**Running training:** standardization GRPO577078 and CISPO577091, v5, started16:38/16:43 UTC. Native Torch/chunk512/microtoken18432,8×8/global64,16k response/32k context. Watch all metrics and source checkpoints through completion around18:25/18:30. They are the only remaining planned4B training. Both optional2h head controls remain unsubmitted and lower priority than reliable validation.

**Repeatability:** first repair failed its unchanged gate:90/96 exact token sequences, one changed correctness verdict,38 versus37 solves. Its full proof is HF5d754e8f0bb56cc3736faf56e7a668271b7be8b0. No stochastic or protected inference used it. New probes577102/577103(v2) run on the same96 questions with the same model and sampler. They also disable CUDA graphs and set SGLANG_DISABLE_AITER_GREEDY_SAMPLE=1 for Torch argmax. Both allocation runtime checks report true. Actual engine reports confirm graph replay disabled. Source b84e61a70 and PLAN_TOY_COUNTDOWN_REPEATABILITY_REPAIR_V2_20261129.md own this repair. Early decode throughput2350–2450tok/s. Finalize both probes, then run toy_countdown_repeatability_qualify into toy-cd-deterministic-qualification-v2/qualification.json. Require unchanged95% token equality and zero changed verdicts. Do not relax a failed gate.

**Secondary validation plan changed before any such inference:** use128 original fresh questions with TWO independently seeded answers each(256 total,192 solvable). Same16k/32k,T1/full support, qualified common profile. The old four-replica plans and inputs are preserved. At the measured throughput their worst-case generation alone could exceed the old30minute cap. New dev checks request40min. Source restore requires exact checkpoint checksums and all reward/arithmetic audits. The preparer defaults2 and the analyzer derives counts from each frozen configuration. Do not stage until v2 qualification passes.

After qualification, stage two fresh references(check-only and give-up), six finalized main checkpoints, then the two std endpoints after finalization. Suggested names toy-cd-common-r2-[condition]-v1. Actual source filenames are in the registry. All use the same128 original tasks and both seeds per task. Preserve any failed or incomplete screen. Compare solvable success, give-up, false give-up, caps, return and tokens separately. Single training seed per condition.

**GSM cold confirmations:** initial577098 completed174/256 and awaits inference finalization. G1701/C1701/G1702 jobs577104/577105/577106 returned183/187/195 of256. All three await full inference finalization. C1702 job577110, G1703 job577114 and C1703 job577115 were submitted. Monitor/finalize them. No new optimizer updates. All use common Triton/deterministic inference. Then run toy_common_gsm_analysis with the common initial and all six endpoints, plot/archive and write the combined report. The six original long trainings are already fully finalized. Their native-AITER analysis is HFeed6ce4a3910bc32d132346591e1fc091d094804, explicitly provisional until this confirmation.

The strong GSM overfit control survived cold reload577077:62/64, all64 verdicts unchanged, loaded parameter checksums exact. Full token sequences matched35/64, so strict text replay failed. No thresholds were changed. The cold result is fully finalized in HFa6b2d69bf26ce9564c21a4b53d9af168b44d9e98. Append it to RESULTS_TOY_GSM_OVERFIT_20261129.md.

**Protected sets:** model inference remains unused. After frozen development selection, evaluate selected policy/reference on146 unique original pairs(86 solvable/60 impossible), TWO answers each(292). The original four-answer plan is preserved. Keep45min per job and start by19:30. Select the trained policy with highest common solvable development mean, lexical tie-break. No training or tuning after selection. If qualification/development cannot finish in time, leave the protected set unused. See PLAN_TOY_COUNTDOWN_PROTECTED_CHECK_20261129.md and toy_countdown_protected.py.

CPU evidence remains archived:3858 exact subset certificates/988 impossible(HF1d378cdee031aa0f05e0175932c24dd4bdb016c0),768 training trajectories/451 independent solves(HF68108d213e191997306fb7ac042031b4fce493ed), and3/180 capped solvable answers with valid unsubmitted expressions(HF4dd94c25fe7c6235288ef05458e810144d5255b4). Reward unchanged.

VM free space was about1.2GiB. Check it as restored historical event files accumulate. Evict only verified terminal copies, retain AMD/HF originals and checksum receipts. Finish Git-mutating helpers sequentially. Every terminal run needs source coverage, final checkpoint, native/W&B verification and immutable HF archive. No checkpoints are uploaded. Read live state before decisions. Historical sections below do not override this handoff.

## Authorization and ownership

Continue the user's autonomous twelve-hour exploration through2026-11-29T20:22:26Z,15:22 Eastern. At most eight of this session's physical AMD GPUs may run simultaneously. The submit helper conservatively counts queued reservations too. No paid judges. No agents were delegated. Session01a1ed24-1032-7731-910b-824f484f5f71 owns this work on the VM, original directory/home/ubuntu/miles. Reuse workstream tcs-async-rl-recon. Do not touch other projects' jobs, even jobs belonging to geney.

Before mutation, read the current workstream revision. Use workstate and rl_job_state.record. Keep STATUS.md generated. Commit and push logical changes. Finish pending submission/finalization helpers before another Git mutation. They commit and push their own registry changes.

## Completed evidence

[The six-seed GSM8K report](RESULTS_TOY_GSM_FIRST_SEEDS_20261129.md) stands alone. All six trials have source trace coverage, checkpoint inventories, complete W&B scalar readbacks and verified HF snapshots. Mean gains are5.47pp GRPO and6.51pp CISPO. Neither is an established winner. The analysis and four plots are in private HF commit efcf01f4094a9614c79d3fa343abef713cd11038 under miles/toy-gsm-first-seeds-analysis-v1. The paired gain plot uses problem-bootstrap95% intervals. Seed-bootstrap intervals resample only three observed seeds.

All initial engine parameter digests match. Baseline greedy correctness still differs12–25/256 between run pairs. [The reproducibility plan](PLAN_TOY_GSM_REPRODUCIBILITY_20261129.md) qualifies deterministic inference with Triton attention. Preserve the existing results and describe this uncertainty.

The initial one-GPU GSM software qualifier completed four updates and is finalized. MI300 failed basic Torch kernels in both library modes. Do not submit MI300 learning jobs on the existing image. Flame host keys remain unverified. No key was changed.

Countdown qualifier v3 completed four updates but solved zero problems. The first prompt produced only invalid calls in greedy evaluation. A fresh demonstration improved legal calls, but qualifier v4 still solved0/32 solvable screen questions. It then failed before training at an unexpected assistant-stop token. Its full raw failure archive is6ae47b947813a3816f6291f7647f3b6df4c916b6. The exact offending token was not recorded, so alternate EOS was a repair hypothesis. The adapter now preserves alternate end-of-text EOS, then inserts a masked canonical turn boundary. The native preflight checks both forms. Unknown suffixes now appear in exceptions.

The first3B qualifier failed before inference after49 seconds because parser validation still used0.5B dimensions. The downloaded model is present. The wrapper now derives the declared model type once for preflight and execution. The unchanged-input repair is v2. The failed-run archive is b6a2ba61105e7c34948b0009156e0b7915787684.

## Submitted follow-up inventory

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
|575292|toy-gsm-grpo-b512-s1701-v1|30-minute64-question batch screen|
|575293|toy-gsm-cispo-b512-s1701-v1|Matched larger-batch screen|
|575389|toy-gsm-grpo-det-s1701-v1|30-minute reproducible-inference learning screen|
|575392|toy-gsm-cispo-det-s1701-v1|Matched reproducible-inference learning screen|
|575481|toy-gsm-checkpoint-reload-v1|Zero-update actual checkpoint reload test|
|575582|toy-cd-3b-checkonly-probe-v1|384 stochastic check-only trajectories, zero updates|

At10:28 UTC the first eight entries were the follow-up reservations. Main Countdown conditions had not launched. At update20 the higher-rate GRPO screen dropped from66.4% to57.0%. Gradients remained finite, entropy increased rather than collapsed, and reference divergence grew. Its three random raw answers included a genuine reasoning error, with correct numeric grading. The later saved endpoints supersede that intermediate observation.

Update at11:09 UTC: the early higher-rate screens are fully finalized. GRPO saved at59 updates after15:01, ending124/256 versus170/256. CISPO saved at48 updates after14:01, ending65/256 versus168/256. Their final entropy values were0.693/0.355 and reference KL estimates0.180/0.431. Caps rose to13.7%/22.3%. Clean save triggers stopped both for quality degradation. The recorded criterion was posthoc. Do not substitute their worst intermediate scores for their actual saved endpoints.

Both deterministic software qualifiers are finalized. Their initial256 response token sequences match exactly across engines/seeds, with174/256 correct. The actual initial parameter digests also match. Four-update endpoints179/256 and176/256 are software qualification, not learning evidence. New deterministic learning screens preserve this numerical mode. The original two-hour AITER controls continue unchanged.

The3B qualifier575193 completed672 seconds/four updates and is fully finalized in HF commit49134e1675adf4a05ec60a516453b7c539551fbb. It solved0/88 solvable training trajectories. Its initial greedy evaluation solved0/32 and falsely gave up on28/32. Random raw examples show some valid arithmetic, but mostly poor subset selection followed by give-up. Its final screen still solved0/32. Probe575582 removes give_up and uses the actual full-support training sampler on384 distinct fresh solvable development questions. It performs no training and creates no new policy checkpoint. This tests available solve signal before any long Countdown run.

W&B config logging now exposes actual inference backend/determinism/head-precision flags and submission time limits. All13 earlier completed training runs were updated through config-only API mutations. Fresh readbacks preserve their finished state and add no history rows. The verified supplement is HF commit8aa90c6fcca4ee68b14015094d01011c28255170. The code uses allow_val_change on SDK resume for these additional recorded fields. API config indexing can lag delivery for about one minute. Do not resend training history to repair config indexing.

All six original matched GSM trials requested16 CPUs and were allocated24 through exclusive nodes. There is no CPU-allocation difference among those six. Their legacy planning metadata says actor_data_parallel_size2, but that unused field is not passed to the wrapper. The actual validated native data-parallel size is1. Actual gradient accumulation is measured by train/num_microbatches, often10–11 for batch256. Use validated native arguments rather than the unused planning estimate.

Countdown3B is Qwen/Qwen2.5-3B-Instruct@aa8e72537993ba99e69dfaafa59ed015b17504d1. The wrapper selects scripts/models/qwen2.5-3B.py through the declared model field. The original GSM model remains pinned0.5B. Each trial starts fresh. Large-model qualification is not a controlled model comparison.

## Runtime and finalization

VM run root:/home/ubuntu/.cache/miles/tcs-async-rl/runs. AMD work root:/work1/aviralkumar/geney/tcs-async-rl. Main cluster clone:/work1/aviralkumar/geney/miles-ian. Detached frozen checkouts and submitted inputs belong to individual runs. Models and images stay on AMD.

toy_submit stages through toy_prepare_run, checks the eight-reservation/deadline limits, records submissions immediately and launches the observer. Use explicit arm reference or cispo. Default dependency is successful qualifier574147. Each host wrapper also clamps the save timer to the absolute deadline. Submitted configurations are immutable.

The observer is gsm8k_watch. Its shared lock now covers bounded staging and verified raw-trace eviction only. W&B uses its own per-run writer lock. A slow history index must not block other runs or retain trace batches. Both rollout_data and evaluations portable gzip files are staged. Terminal completion requires every remote trace to drain. The archiver keeps an immutable per-file SHA256 index before eviction. Earlier premature completion markers were preserved and replaced after draining.

The bounded copy owner retains1GiB VM free, with64MiB batches or one larger atomic file. The observer prechecks reserve plus one batch. Legacy unbounded behavior keeps its original2GiB guard. VM free space was about2GiB. Do not accumulate unbounded copies. Do not delete other projects' files. Earlier cold-copy evictions have immutable verification proofs.

When the observer writes monitor-complete.json with zero remaining traces, run python3 -m experiments.tcs_async_rl.toy_finalize --directory RUN. This rechecks actual scheduler state, source checkpoint boundary and every remote trace's verified archive coverage. It reads every native W&B scalar, computes paired statistics, uploads a frozen snapshot, writes evidence/toy_trials/RUN.json and records completion. It does not reload the checkpoint. A failed allocation needs a separate failure diagnosis and verified archive, not this successful-run finalizer.

The new evaluation_only driver mode stops after initial evaluation regardless of its score. It writes control-complete.json with zero new optimizer updates. The generic toy_finalize helper does not support zero-update inference runs. For575481 and575582, verify the empty native training history, all source trace coverage, expected inference comparison and immutable HF upload directly, then record completion. Zero W&B training rows are expected for these jobs. Do not label that as a reporting failure.

W&B readback must use uv run --no-project --with wandb==0.31.0 python. The repo's minimal .venv does not provide a real wandb.Api. Do not use a second SDK version or read credentials. Retry indexing without resending acknowledged rows. Source training remains distinct from reporting failures.

archive_snapshot excludes its mutable verification receipts. Use it for final snapshots. archive_chunks verifies then evicts raw portable copies. Run artifacts go to3N3G/internalization-runs, miles/RUN. Checkpoints are not uploaded. Final HF commits include previously uploaded trace paths, and the archive index links their original immutable verification receipts.

## Next decisions within the approved exploration

First require a working Countdown adapter and inspect stochastic successful solves. Improved invalid-call cost alone is not solving. If3B has usable signal, measure tool/evaluation throughput before choosing main condition time limits. Compare solvable/check-only, mixed/check-only, and identical mixed/check-plus-give-up inputs with matched losses. All protected Countdown files remain unused for inference so far. Select only on fresh development data, then evaluate protected data once.

AMD work filesystem had398GiB free at10:26 UTC. A3B distributed optimizer checkpoint may be about43GB. The existing retention hook keeps one completed checkpoint, with two during saving. Six full-state conditions can approach the remaining space. Plan checkpoint intervals and concurrent save peaks before main submissions. Preserve existing final checkpoints. Do not treat filesystem-wide free space as an unchanged guarantee.

At11:05 UTC filesystem free space was302GiB. Later0.5B checkpoints will consume more. Plan a smaller number of full-state3B trials, or qualify model-only checkpoint saving before a six-condition sweep. No-save-optimizer behavior has not yet been tested here. Existing checkpoints must remain intact. The two-hour runs should request their final save around12:26 UTC, with exact timings in their submissions.

Continue foreground supervision through terminal state, checkpoint inspection, W&B and HF verification. A queued job or background observer alone does not finish the task. At the absolute deadline, prevent our queued jobs from starting and keep all work within the approved window. Never cancel foreign jobs. Produce the final report with uncertainty, raw examples, plots, total compute, failures and retained limitations.

## Update at11:42 UTC

The batch512 screens are fully finalized. GRPO575292 completed64 updates,165→184/256. CISPO575293 completed84 updates,172→171/256. Their HF commits areb91dd68c84c5791a8cfac0b63a5bc824b4373a7e ande7a717f5671f588549c9ff1215618403365e77c4. Actual accumulation was about19–23 microbatches. This single-seed screen does not show a consistent larger-batch benefit.

The reproducible-inference learning screens are fully finalized. GRPO575389 completed94 updates,174→175/256, paired95% change interval[-4.69,+5.47]pp. CISPO575392 completed126 updates,174→179/256, interval[-3.52,+7.42]pp. Their HF commits arecdaa5367d1fb4617eccb58faff81f137e199b94d and177794be07298aae75004b2c0f581c9545870ab3. Both intervals contain zero. The old AITER-based gains retain the documented inference-reproducibility limitation.

Regularization plan:PLAN_TOY_GSM_REGULARIZATION_20261129.md. Entropy coefficient0.001 and reference KL coefficient0.01 are separate changes, each with matched losses and deterministic Triton. GRPO entropy575804, CISPO entropy575811 and GRPO KL575869 are submitted. CISPO KL is prepared, not yet submitted at this snapshot. Each is at most30 minutes and one GPU. These are exploratory single-seed screens. Extra direction checks affect diagnostics only.

Countdown tool-only probe575582 is fully verified:1/384 solves, zero optimizer updates, HFbc4db4e635ab37999481d82ded0b6f006a11ae95. Recomputed search metrics find7.59 unique valid expressions per trajectory and18.0% exact within-trajectory repeats. Positive-planning probe575793 is fully verified:0/384 solves and383/384 capped, HFa559508f5cb452d80105bbe92b410c2d2b46a6c4. Random raw answers show256-token planning turns cut before a tool call, unavailable cards and unsupported claims that the checker is broken. The new inference finalizer replays every reward and saves all successes plus three fixed random failures. Do not use a shaped-return rise as evidence of solving.

PLAN_TOY_COUNTDOWN_TURN_BUDGET_20261129.md prepares probev3 with the same384 tasks and prompt, changing only per-turn tokens256→1024. The adapter now owns generation_limits(), which staging derives and GPU preflight checks. Global response4096, context8192 and40 calls remain fixed. Old frozen sources retain256. Probev3 is prepared, not yet submitted at this snapshot. No main Countdown RL condition has launched.

Reload diagnostic575481 failed before inference/optimization because finetune=True reset the restored iteration tozero. The initial guard then compared learned checkpoint weights with HF initialization. Actual DCP loading succeeded before that assertion. Failed evidence isHF76c48b1efd76da1a18534c63e88e7a1f56d6049c. Repair575885 usesfinetune=False, no_load_optim/no_load_rng=True andreset_rollout_state=True. Keep the equality guard. It should take the existing resumed-policy double-broadcast path, then compare all256 tokens and published weights against source iteration3. SeePLAN_TOY_CHECKPOINT_RELOAD_REPAIR_20261129.md. It remains unqualified until actual successful comparison.

PLAN_TOY_GSM_OVERFIT_20261129.md prepares two40-minute optimization checks on64 uniformly selected original training questions. Their evaluations intentionally use the same64 questions. They are training-accuracy diagnostics, not generalization evidence. Both start fresh with the original1e-6,32x8 batch and deterministic inference. They additionally qualify model-only distributed checkpoint saving throughno_save_optim=True. Before relying on that mode for larger-model sweeps, measure checkpoint bytes and reload an actual saved policy. These two runs are prepared, not submitted at this snapshot. No existing checkpoint was deleted.

At11:40 the two-hour AITER controls still ran. GRPO reached420 updates with191/256 development correct. CISPO's latest380-update score was182/256. These are interim observations, not endpoints. Preserve the original save deadlines around12:26 UTC and inspect all curves before interpretation. A temporary final W&B readback lag on the deterministic CISPO run resolved on retry without resending training rows.

VM free space was about1.7GiB. Our W&B transport caches total only~90MiB. No broad cache deletion was performed. The bounded observer's1GiB reserve and64MiB transfer batches remain essential. Source evidence is retained on AMD and immutable HF. About286GiB remained on AMD at11:32, subject to later writes. New inference-only jobs create no checkpoints.

## Update at12:21 UTC

The entropy screens are fully finalized: GRPO575804 ended122 updates,174→178/256, HF7499ea11f9f47b244330bea2ae5e1545d29fdf7f. CISPO575811 ended96 updates,174→179/256, HFc07cd361f11d0d1009b272d64fad4152301f15aa. Reference-KL GRPO575869 ended90 updates,174→182/256, HF794685c26af276fc4fde6ce9ab9726323e108937. Each paired95% interval contains zero. Matched CISPO KL575890 is temporarily held in the queue. Do not interpret an unfinished matched screen as a loss comparison.

Reload575885 completed and is fully archived, including the W&B correction, in HFbfc00d90e993f8acd657bcf1238c383889535881. Every published parameter checksum matches the source. All256 numerical correctness verdicts match,179/256. Full response tokens match247/256. The strict token-reproducibility diagnostic therefore failed. Exact weight restoration passed. Some incorrect numerical answers and wording differ. Do not relabel this as fully deterministic generation.

Checkpoint loading also restored four historical optimizer events. The original monitor published those four old rows. Their timestamps predate this submission. rl_smoke.initial_optimizer_updates now consumes evaluation_source, and the inference verifier checks both the boundary and timestamps. Source policy weights and all old events remain preserved. The monitor was rerun with zero actual new updates. toy_inference_wandb verified those four rows against the source, renamed the W&B run[INFERENCE ONLY], annotated the history as inherited, set actual new updates tozero and retained its finished state. It sent zero new history rows. The corrected final archive includes that API readback proof.

PLAN_TOY_FP32_HEAD_20261129.md prepares four-update source qualification576071 and an as-yet-unsubmitted reload. Both use deterministic Triton and sglang_enable_fp32_lm_head=True. This is inference projection arithmetic, not a FP32 training head. The source also qualifies no_save_optim=True. Inspect bytes and actual policy reload before relying on that storage mode. Reload config toy-gsm-fp32head-reload-v1 is prepared. Submit it after576071 completes. Source iteration must be3 if all four updates succeed.

The two40-minute GSM training-subset checks575914/575932 are submitted but temporarily held. They intentionally train and evaluate on the same64 random original training questions, with model-only checkpoints. Their results are optimization diagnostics, not held-out accuracy. Release them and575890 once the two short diagnostic jobs have started.

Countdown larger-turn probe575886 is fully verified, HF41a653f950a0de9b90786b10517d25f97d461846. It still solved0/384 and capped382/384. Mean unique valid expressions was1.44. Increasing planning length alone did not fix this prompt/model pair. No main Countdown RL has launched.

New smaller-target data is prepared, not trained:1024 fresh solvable training questions,128 fresh development questions, targets100–299. Cards remain ten distinct numbers2–99, with exactly four used and positive-integer arithmetic. Training/dev seeds112/113 yielded2000/500 draws in25 seconds. Protected146 pairs and both old fresh candidate pools are excluded. Source and exact witness evidence are in HFa3918fdda3354b1109958ae1ffca313af6652caf. The model never sees the witness. Probe575975 is queued for20 minutes on one GPU, using the frozen original tool-only scaffold and version3 reward. SeePLAN_TOY_COUNTDOWN_SMALL_TARGETS_20261129.md. Require actual successful checks before its planned longer training. The small target range is a new curriculum distribution, not evidence of four/five-digit improvement.

Reward version4 is validated offline on all1152 saved probe trajectories. Version3 rewards replay exactly. The best capped failure is now-0.75, below the worst40-invalid-call budget failure,-0.73. A one-call solution remains0.998. Old tool-only mean return changes counterfactually from-0.628 to-0.739. The worse positive-planning prompt changes from-0.443 to-0.842. No new inference or optimizer step was used. Evidence isHF781a3dd64c826a25dab4087d730ecd9a409220ac andPLAN_TOY_COUNTDOWN_CAP_REWARD_REPAIR_20261129.md. Preserve version3 observed results and label these new scores as counterfactual.

Live archiving had a real bug: copies were capped below64MiB, but upload waited to reach at least64MiB. Atomic files left a gap that could never fill. Long-run traces stayed on AMD without live archive progress. The fixed observer flushes a partial batch whenever source files remain. Its regression test covers that gap. Six live/pending monitors were safely restarted only in their waiting phase, after verifying their session and exact command. No GPU job was modified. The two long runs' verified archive counts rose fromzero to464/278 by12:17 and were still increasing. Keep checking backlog and completion, not only optimizer metrics. The shared staging/upload lock still serializes archives. No speculative lock-architecture change was made.

At12:14 direct AMD events showed646 GRPO and603 CISPO updates, finite gradients. At audited update500 both advantage-weighted surrogate gains were positive, about0.00089. Recent consumed rewards averaged0.735/0.734. Raw unfiltered rewards averaged0.717 for both. Mean stale groups filtered per update was1.38/1.17. This exposes a modest selection gap, not evidence that most data was discarded. CISPO entropy fell more than GRPO. The long controls still keep their original two-hour budgets, with save requests around12:26 UTC.

At12:16 all MI350 single-GPU and eight-GPU nodes were allocated. Scheduler forecasts placed our pending jobs at12:31 or later. Larger nodes were also busy, so no new topology was introduced. Queue forecasts are not commitments. Only own pending job priority was changed. AMD had264GiB free. VM free was near1.5GiB. A metadata-only inventory found about108MiB of our completed logs with verified immutable copies. None was removed by that inventory. Keep the bounded archive reserve and do not delete other projects' files.
