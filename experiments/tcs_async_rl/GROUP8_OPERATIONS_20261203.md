# Eight-answer TCS run operations

The [approved plan](GROUP8_FULL_SUPPORT_PLAN_20261202.md) owns the protocol.
The [authorization](evidence/group8_authorization_20261203.json) records original weights, fresh compute and uncapped judging.
Owner: Codex session `01a1ed24-1032-7731-910b-824f484f5f71`, VM directory `/home/ubuntu/miles`.

## Sequential phases

1. Before screen: [config](checkpoint_screen_group8_before_v2.json), run `easy-medium-group8-before-v2`.
   Two hours on8 MI350 GPUs,12 pinned questions and32 answers per question. Zero optimizer updates.
2. Training: [config](rl_easy_medium_group8_v3.json), run `easy-medium-group8-v3`.
   Twelve hours on8 MI350 GPUs, original weights,32 questions ×8 answers per update.
3. After screen: derive a new config from the before-screen only after verifying the actual saved checkpoint.
   Pin that real iteration and its publication event. Preserve all used configs. Two hours on8 MI350 GPUs.

VM run roots are `/home/ubuntu/.cache/miles/tcs-async-rl/runs/`.
AMD run and frozen-checkout roots are `/work1/aviralkumar/geney/tcs-async-rl/runs/` and `checkouts/`.
Use GitHub to stage each clean committed source revision. Register each submission immediately in `jobs.jsonl` through `rl_job_state.record`.
Never duplicate a submission with an unresolved submission intent.

## Scorer and supervision

The [new scorer config](judge_reference_v5_uncapped_20261203.json) changes only the old dollar cap to explicit null.
Pricing, model, high reasoning effort, prompt, rubric and retries remain identical.
The ledger begins at zero. Do not copy the old experiment's ledger.
Run `runtime_controls` against the actual local scorer before baseline generation.
Inspect all reference/empty/irrelevant control receipts. Failure must stop submission pending diagnosis.
Credentials remain inside the authorized VM client. Never copy credentials to AMD.

Use owned user-systemd units for the scorer and allocation-specific tunnel during screening.
Keep foreground checks through scheduler termination, publication equality,384 valid samples, archives and result validation.
Close those units before ledger/cache transfer to the next phase.
Use the existing managed `supervise` entrypoint for training. Verify its scorer, tunnel, guard and heartbeat.
The guard retains the90.70GB save reserve and requests a final save after11 hours. Judging is measured without a dollar stop.
An earlier operational save reserve may only shorten the allocation and requires exact run ownership.

## Evidence checks

Verify baseline HF tensor equality and three agreeing engine publications before accepting its scores.
Validate the first training update contains32 groups of8 and256 real, trace-linked grades.
Check finite losses and gradients, quality/cap advantage scales, normalized reward variance, entropy, reference KL,
trainer/rollout mismatch, clipping, effective sample size, staleness, dynamic microbatch counts and actual weight publication.
Read seeded raw graded proofs, especially groups with constant rewards or large score gaps.
The final screen uses the same input/sampling/grader fingerprints and paired question-bootstrap analysis as the baseline.
Upload result artifacts with immutable hash readback. Keep model weights off the VM and preserve existing source136.

## Baseline submission

AMD job585897 was submitted at2026-12-03T06:21:14.752193UTC from source`ec7a9b347dd87a09ce25d6fbccd273ff6ef5b066`.
All36 actual scorer controls passed, with0.0184962USD recorded and no unresolved reservations.
The new ledger is independent of the closed previous experiment.
At06:22UTC, the scheduler reported PENDING/Priority and estimated16:12UTC, or11:12a.m. Eastern on December3.
This is a provisional forecast. No generator rollout or optimizer update had started.
The149-file [prelaunch archive](https://huggingface.co/datasets/3N3G/internalization-runs/tree/75da45828dfab5a6d6a0ebb75cf19c856fa4cd73/miles/group8-prelaunch-20261203-v1)
passed immutable checksum verification for all1717005 bytes.
Scorer and tunnel units are `miles-group8-before-v1-scorer.service` and `miles-group8-before-v1-tunnel.service`.
The additional `supervise_screen` monitor preserves a heartbeat, validates zero-update execution and closes owned helpers before archival.
Its session/PID checks prevent stopping another process. The frozen GPU checkout remains unchanged.

The pretraining audit found that `diagnose_rl.trace_summary` assumed restricted-support CSR masks.
The new audit explicitly accepts absent masks only for the recorded full-support launch.
It still checks every selected-token log probability, loss mask and weight-version span. Missing old masks remain errors.
All37 diagnostic/multigroup/screen tests pass. This changes analysis only, with no GPU-config or reward change.

A complete CPU fixture now audits32 groups of8 under full-support sampling, including all256 trace rows and raw examples.
Downstream summaries retain absent restricted-support measurements as null. All39 focused tests pass.

## First baseline failure and recorded-stop repair

Job585897 failed after1223 allocation seconds, with217 preserved generations and zero optimizer updates.
Sample176 emitted EOS token248046 at74971 tokens without closing its thinking block. Its status is completed, not truncated or aborted.
The old hook rejected that legitimate empty final before any scoring request. This is a finish-handling bug, not a GPU or provider failure.
All1276 artifacts/115685388 bytes passed immutable verification at`00d2062d64fad68a8edcda53769295b33ad679a8`.
Scorer, tunnel and monitor closed under their exact recorded session/PIDs.
The [repair evidence](evidence/group8_baseline_inference_repair_20261203.json) owns the exact failure and validation.
Protocol4 distinguishes a recorded normal model stop from a cap. Empty finals from either receive actual rubric judgments.
Unknown/aborted inference and provider failures still raise. The completed empty answer gets no cap cost because it did not reach the cap.
Rerun the full384-answer screen with the same questions, source weights, seed, sampling and v5 judge using`checkpoint_screen_group8_before_v2.json`.
Use`rl_easy_medium_group8_v2.json` for the later training phase after qualification. No used configuration was edited.
The narrow v6 prompt remains an unselected diagnostic candidate. Generation repair does not depend on selecting it.

Before replacement submission, the exact failed74971-token response passed the actual VM HTTP scorer under protocol4.
All48 runtime controls pass, including both completed-empty and capped-empty cases. The new source remains`c0781e5e4`.


Replacement baseline586061 started at2026-12-03T08:41:03UTC on AMD. The actual original HF comparison passes across3 engines and1416 tensor records per engine.
The full-support native arguments remain unchanged. At08:53UTC,138/384 answers were graded and140 generated, with no optimizer update or monitor error.
The [fresh40 judge check](GROUP8_JUDGE_FRESH_CHECK_20261203.md) did not select v6. Retain v5 for baseline and training; no offline regrade is needed.

At08:59UTC, protocol4 handled an actual normally completed empty final at20635 tokens (sample96) and continued generation.
The [v2 startup receipt](evidence/group8_baseline_v2_startup_20261203.json) records the native8/256/32 grouping, p1/k−1/T1 settings and a full-support selected-logprob trace with no restricted-support mask.


The replacement completed384/384 answers with zero optimizer updates and passed full source/receipt checks. All6 medium questions show varied positive rewards.
All2720 files/500007303 bytes are verified at`a4a39fc45566f8411ceb0c4ddb7d483aa0404672`. The scorer/tunnel closed before exact ledger transfer.
The new-experiment ledger is0.8716932USD, with622 reservations and622 settlements; no old pre-group8 budget was inherited.
All12 seeded raw proofs and one seeded full-credit sensitivity proof were reviewed before submission. Partial-credit ambiguities are retained in the review.
The full236-question training scorer passes48 actual HTTP controls on all12 baseline questions under protocol4. This is a runtime smoke check; the older236-question static judge controls remain the qualification record.
An unmanaged preflight child exited with its tool launcher before controls; no provider grade or GPU job was affected. A user-systemd unit fixed ownership, and it was closed after48 passing controls.
Freeze GPU source at`c0781e5e4a18e765241753c8390e69fd8d3f1162`, preserve the used configs, and submit the approved12-hour training job next.


Training job586577 was submitted at2026-12-03T09:26:50.058976UTC from the frozen c0781e5e4 source; the registry receipt is committed.
It remains PENDING. The09:27UTC provisional forecast was12:01UTC, or07:01 Eastern.
The first supervisor unit omitted the workstate/push-run executable directory. A first PATH retry omitted that same directory. Both failed before allocation and closed all owned children.
The validated environment is`PATH=/home/ubuntu/dotfiles/bin:/home/ubuntu/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin`.
An actual user-systemd probe resolves workstate,uv,push-run,ssh,git. The live unit is`miles-group8-v2-supervisor-r3.service` with PID3335729.
Its scorer,tunnel,guard PIDs are3335736,3335973,3335974. All belong to session01a1ed24-1032-7731-910b-824f484f5f71.
Health matches the236-question set and protocol4. The corrected monitor committed and pushed the PENDING registry update. No GPU job was resubmitted.
See[evidence](evidence/group8_supervision_repair_20261203.json). Never restart a monitor without this executable PATH and actual user-service environment check.


The [training prelaunch snapshot](https://huggingface.co/datasets/3N3G/internalization-runs/tree/82720adc1001a66957272bda611b55eec1dffdf1/miles/group8-training-prelaunch-20261203-v2) verifies2375 files/37261561 bytes.
It preserves the exact budget/cache handoff, actual scorer controls, submitted configuration and all monitor-repair records.
It also preserves the post-screen raw-proof review and an eviction receipt for219512845 bytes of duplicated VM answer caches.
Only hash-verified VM copies were evicted. The combined384-answer trace, seeded examples, AMD originals and model checkpoints remain.
The [standalone baseline report](RESULTS_GROUP8_BASELINE_20261203.md) separates inference results from training.


Training attempt586577 failed after57 allocation seconds in argument validation, before any model load, generation or optimizer update.
The failure-save guard accessed use_critic before the parser derived it. Its successor sourceb1330f389 moves the same guard after that assignment.
The exact old error reproduces with a fresh namespace. All42 focused tests and Ruff pass; PPO actor/critic launches remain rejected.
All2390 files/37652377 bytes of the failed attempt are verified at`e2e308d18b03c5051ec322897ff15c6d97652a23`. W&B has zero training points, and checkpoint inventory is empty.
The [repair plan](GROUP8_PARSER_REPAIR_20261203.md) freezes the unchanged v3 experiment and parser-only devel validation.
Devel job586768 was submitted fromb1330f389 with4 CPUs,0 requested GPUs and a10-minute cap. It starts no model or Ray cluster.
The v3 full-collection scorer passes48 HTTP controls and is closed again before eventual supervised launch.


## Current replacement586789

The parser-only diagnostic586768 passed the full native parser and both native-config tests, with zero model or optimizer work.
Replacement586789 was submitted at2026-12-03T10:37:25UTC from frozen source`b1330f3891cf0358aef83d5a893c7b52f48554d8`.
The v3 configuration preserves the same original weights and all mathematical training settings.
The first monitor rejected a manually copied raw approval snapshot because it expects the resolved container metadata.
Preserve that raw file and use existing `load_configs` output, as the normal launcher does. No GPU configuration changed.
At10:41UTC, supervisor`miles-group8-v3-supervisor-r2.service`, PID3344493, and its scorer/tunnel/guard children were healthy.
The scheduler reports PENDING/Priority. The local scorer matches protocol4, Luna/high and the236-question collection.
See [monitor attachment evidence](evidence/group8_training_monitor_input_repair_20261203.json). Training memory and optimizer behavior remain unmeasured.

At15:37UTC, job586789 remained queued after five hours. AMD reports3 MI350 nodes allocated and1 down.
Both MI300 eight-GPU nodes are allocated. All8 usable MI250 eight-GPU nodes are allocated.
No idle eight-GPU alternative was observed. Keep the submitted MI350 run unchanged.
The scorer and monitor remain healthy, with no new ledger charges or optimizer updates.
See [scheduler capacity](evidence/group8_scheduler_capacity_20261203.json).

At18:07UTC, read-only Flame queries confirmed working SSH and no own jobs.
All8 nodes shown as mixed already allocate all8 GPUs. The remaining29 preempt nodes are allocated.
No idle eight-GPU alternative was observed. The checked Flame code paths are absent.
The earlier toy operations also record basic MI300 Torch-kernel failures in both library modes.
Keep the qualified MI350 run unchanged. See [alternative capacity](evidence/group8_alternative_capacity_20261203.json).

## Quiet waiting and start notification

The user requested event-triggered wake-up instead of foreground queue polling on December3.
The installed Codex CLI supports `codex queue --thread <owning-session> --message <text> --resume`.
A live delivery test queued message01a23da2-912a-7883-9974-6456265a4dcb to this exact existing session, with no resume warning.
The new opt-in `notify_thread` hook uses the existing supervisor scheduler observation. It adds no scheduler poll or GPU job.
It stays silent while queued and sends one wake-up on RUNNING, or terminal state before startup.
Durable intent and receipt files prevent duplicate messages after interruption. Uncertain delivery requires reconciliation.
All22 notification/checkpoint checks pass, including quiet queued states, ownership, terminal-before-start and duplicate suppression.
The GPU source and submitted training configuration stay unchanged. Restart only the owned VM supervisor while the job is still queued.
After allocation, resume the approved detailed audit and finalization. The updated repository rule records this queued-phase exception.

## Actual allocation and initial source verification

Job586789 started at2026-12-04T03:49:07UTC,22:49 Eastern on December3, after17h11m42s queued.
The allocation-start hook automatically resumed this same Codex thread within seconds. No foreground queued-agent polling was needed.
Native argument validation passed. The actual original load/ref-load,8 answers,32 draws,batch256,T1/p1/k−1 and thinking flags match the approved configuration.
The initial HF equality check passed for all3 engines and1416 tensor records per engine. GPU source remainsb1330f389.
Actual engine memory fraction0.612 is the framework-adjusted value of the requested0.72; it matches all baseline engines.
Both baseline and training report the same PyTorch sampler, Triton linear attention and disabled FP32 LM head.
Batch256 backward memory, first real grades and first optimizer metrics remain pending.
The [startup evidence](evidence/group8_training_startup_20261204.json) also records the caught optional TileLang metadata timeout and nonfatal Ray free-percentage warning.
The owned Ray dashboard reports200GB object-store capacity and zero startup usage; scratch free space remains above the90.70GB checkpoint reserve.

## First consumed batch

Rollout0 became ready at04:23UTC after1795.17 seconds of generation. Its256 samples form32 distinct question groups of8.
All256 real judge receipts,12,801,684 selected-token log probabilities, binary loss masks and weight-version spans passed validation.
All tokens use original weight version0. No restricted-support masks are present, as required by p1/k−1.
The batch has3 easy and29 medium questions. Mean raw score is2.84375/7, with medium2.452586/7 and easy6.625/7.
28/32 groups have varied quality scores. Normalized within-group population variance is0.03248565.
There are14 caps, including11 empty capped finals, plus1 normally completed empty final. Each was actually graded.
Quality advantage standard deviation is0.874999; combined standard deviation0.878244. Maximum absolute cap advantage is0.04375.
The per-sample quality centering/standardization, centered cap term and their sum match the consumed metadata.
The [first-batch evidence](evidence/group8_first_batch_20261204.json) contains every group and exact receipt/trace checks.
The fresh blinded medium answer received1/7, matching all5 pre-labeled rubric decisions. Targeted6/7 and1-versus7 proof checks remain score-aware.
A first audit selected a sibling variant by shared paper/node labels. Its failed freeze and accidental score reveal are preserved and excluded from blinded-agreement counts.
All later audit lookups use the full question hash. The actual training reward hook already used that hash.
One-minute GPU telemetry is running under`miles-group8-v3-gpu-telemetry.service`, PID3505114, and exits when the owned job terminates.
At04:29UTC, no optimizer update had completed. Training memory and timing remain runtime checks.

At04:33UTC, private W&B project access passed for geney/tcs-async-rl through the CoreWeave endpoint.
The native single writer still correctly waits for a completed optimizer update and weight publication.
The reference and pre-update direction-check passes finished before actor_train began at04:31:25UTC.
MTP head detachment is enabled in the actual native arguments. Its auxiliary loss is configured to train the MTP layers rather than the main policy heads.
The opt-in start-notification hook now also applies to the future matched screen supervisor. All18 notification/screen checks and Ruff pass.
No final-screen configuration or GPU job has been created before the actual source checkpoint exists.

## First successful optimizer update and W&B

Optimizer0 finished at04:50:23UTC. The post-update direction probe and three-engine publication completed by04:54:19UTC.
The actual256-answer update accumulated135 dynamically packed microbatches. Both optimizer learning rates are1e-6.
Policy loss−0.00558435, gradient norm0.07510494 and full-policy entropy0.5939633nats are finite.
The initialization divergence is numerical zero. Trainer–rollout sampled divergence is0.00036182, ESS ratio0.999275 and clipping fraction0.
On the same consumed batch, the clipped surrogate gains0.000109855. Positive-advantage mean log probability rises0.00007021; negative-advantage falls0.00016013.
This is an execution-direction check, not evidence of better fresh answers.
All3 rollout engines agree on1416 tensor records.470 main language-model records changed from original weights.
One-minute samples reached187.39GiB on288GiB cards. This is a sampled lower bound, not an allocator-exact peak.
Actor backward/optimizer time is1137.04s. The complete training wrapper, including reference and direction probes, takes1845.02s.
First rollout generation takes1795.17s. The next batch was already prefetched under version0 and has staleness1.
Its5.56s ready-buffer delivery is not model decoding throughput.
W&B API readback confirms exactly1 optimizer point at native ID0, with values matching the native events.
The [dedicated group-eight view](https://forge.coreweave.com/wandb/geney/tcs-async-rl?nw=yfq4sob61sw) separates return, policy health, generation and coverage.
All16 plotted metrics have finite values on audit/optimizer_step. Both prior workspaces and existing history remain intact.
See [first-update evidence](evidence/group8_first_optimizer_20261204.json). Continue through terminal state, actual checkpoint and matched final screen.

## Two-hour review cadence

At05:12UTC on December4, the user changed agent supervision to a deep review every two hours.
The deterministic supervisor and one-minute GPU telemetry remain active. No GPU job or healthy service was changed.
The foreground per-update polling loop was stopped. A one-shot persistent user timer will wake this exact existing thread at07:12:37UTC,02:12:37Eastern.
The verified Codex queue/resume mechanism already delivered both the benign test and this allocation's actual start notification.
Each deep review must inspect all native optimizer metrics and publications since native optimizer0, current real proofs, question mix,
service and storage health, archive receipts, and W&B coordinates. The first review must then arm its successor before ending quietly.
The run-local scheduled-review.json owns the next timer, previous review cutoff, job/thread identity and full review message.
The [cadence receipt](evidence/group8_review_cadence_20261204.json) preserves the initial timer's active state and next firing time.
Terminal review still requires actual checkpoint verification, immutable archives, W&B closure and the approved matched final screen.


## Terminal closure, December4 at16:05UTC

Training586789 completed23 native updates, saved actual checkpoint22 and passed every runtime-acceptance check. The approved walltime-save guard stopped it after11:08:27. All5888 consumed grades were verified. W&B is finished with23 distinct optimizer coordinates and native scalar equality.

The [final terminal verification](evidence/group8_training_terminal_verification_20261204.json) verifies33463 original artifact paths and8272254379 bytes at the [corrected immutable snapshot](https://huggingface.co/datasets/3N3G/internalization-runs/tree/86fd4a4333b7177f3f81a000af39adbd84102867/miles/easy-medium-group8-v3). This includes all6228 previously evicted traces at that same final revision. Existing remote objects, AMD originals and checkpoint22 remain. The initial f29c23973cb2787a01d522feef3c65c5a8851728 snapshot and the old report are preserved. The [archive repair](GROUP8_ARCHIVE_REPAIR_20261204.md) also records directory-limit and rate-limit handling. The report generator now derives group size, batching, model and judge settings from saved metadata. It previously printed historical defaults.

Matched final evaluation592549 is PENDING from frozen sourcefc54bfba6, using[checkpoint22 screen configuration](checkpoint_screen_group8_after_v1.json). Its48 actual judge controls pass. Unitsmiles-group8-after-v1-scorer/tunnel/supervisor remain healthy. The supervisor refreshes eligible capacity every10 minutes and owns the verified allocation/terminal-before-start hook to this existing thread. No duplicate job was submitted.

Training review timers have ended. Wait quietly for that screen hook. On allocation, verify the restored22 publication and zero new optimizer updates, inspect actual generation/grades and arm a two-hour deep review if still active. At termination, finish384 sampled answers and immutable receipts, then compare against original-weight baseline586061 using the planned paired-question bootstrap. Keep the frozen v5 judge despite the recorded[explicitness boundary](../../QUESTIONS.md). No held-out or multi-seed gain is claimed.


The user requested a completion wake on December4. The [completion observer](evidence/group8_completion_wake_20261204.json) is active for592549 in this same thread. It reads the existing screen heartbeat and sends one separately receipted terminal wake, including failures. It adds no Slurm polling, job submission or healthy-service restart. The existing allocation hook remains for startup checks.


## Matched evaluation startup, December4 at20:08 Eastern

Evaluation592549 started at01:02:12UTC on December5. Frozen GPU source remainsfc54bfba6. All three engines match saved checkpoint22 across1416 tensor records, including two verified transfers. No new optimizer update occurred. The first22 actual grade receipts verify, with scores6 and7. These available early easy responses are a runtime smoke check, not an improvement estimate. The selected raw simplex construction and its actual judge receipt remain in `startup-graded-example.json` inside the run archive.

One scheduler SSH timeout had killed the tunnel while queued. Only that failed unit was restarted. Its PID receipt was updated. The VM controller now retries that transient failure without connecting from an unknown allocation state. All4 targeted tunnel tests pass. Healthy scorer/screen/completion services were not restarted, and the GPU job was not changed.

The [startup evidence](evidence/group8_after_startup_20261205.json) records matching inputs, sampler, grader, weight publications, real receipts and sampled GPU memory. Maximum sampled memory is184.96GiB on a287.98GiB card. Shared scratch has43.73GB free. Its95%-full Ray warning is recorded, with no observed allocation failure. The completion hook stays armed. A conditional review timer is verified for03:06:36UTC and stays silent after a terminal heartbeat.


## Matched comparison closed, December4

Evaluation592549 completed384 answers in35:46, with exit0:0, zero optimizer updates and no new checkpoint. Its841187693-byte archive verifies22757 files at`638527962578f2954131738343e4d8984a05f676`. Source checkpoint22 and all three restored engine publications match. The owned scorer/tunnel/completion helpers exited, and the obsolete03:06UTC review timer is stopped.

The comparison verifies all768 grades and preserves24 seeded raw examples. Its45,650,522-byte immutable archive verifies47 files at`8ff74adff1bbf6858f3d8094a4f342ae887bb19e`. The [result report](RESULTS_GROUP8_MATCHED_20261205.md) links the actual archive and dedicated W&B evaluation run. W&B has two verified points on completed training updates0 and23. The original training history stays at23 unchanged points and finished state. The [complete evidence](evidence/group8_matched_comparison_20261205.json) includes paired bootstrap intervals, item-level counts, actual archive receipts and the summary-only cross-link proof. Final shared judge ledger is14.0074194USD. The analysis made no new provider call or GPU submission.

The approved experiment and its result publication are complete. Further training or changed settings require a new research decision. Existing original weights and all protected checkpoints remain.
