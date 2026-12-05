# Held-out original/final evaluation operations

The user authorized both evaluations and verified-copy VM eviction on December5. A surviving verified copy may be on AMD, Hugging Face or Box. The separate new RL request is **deferred** while the user considers its goal. The requested future filter is static exclusion of problems that started at7/7 in the previous run, not live sample/group filtering. Any future training must exclude all FOCS/STOC2026 cohorts, including every held-out question, not merely this120-row selection.

| Arm | AMD job | VM run suffix | Reward port | Source |
|---|---|---|---:|---|
| Original |593972|heldout120-4b-before-v1|18521|Original pinned4B weights|
| Trained |593973|heldout120-4b-after-v1|18522|Actual checkpoint22,23completed updates|

Both were observed PENDING at05:29UTC. The scheduler's earlier estimate was around08:09UTC,03:09Eastern, subject to change. Each requests one4-hour8×MI350allocation. Each evaluates all120questions with eight answers,960answers per arm, and zero new optimizer updates. No training job was submitted.

- GPU source commit:`92321935e1cac1e668e7f027f89dd7fc2d975f25`.
- VM frozen runtime checkout:`/home/ubuntu/.cache/miles/tcs-async-rl/checkouts/heldout120-evals-v1`.
- VM run roots:`/home/ubuntu/.cache/miles/tcs-async-rl/runs/<suffix>`.
- AMD worktrees:`/work1/aviralkumar/geney/tcs-async-rl/checkouts/<suffix>`.
- AMD outputs:`/work1/aviralkumar/geney/tcs-async-rl/runs/<suffix>`.
- Each run's`submission.json`pins its actual job ID, source commit and owning session`01a1ed24-1032-7731-910b-824f484f5f71`. Do not resubmit or restart healthy services.
- Both input bundles share SHA256`cd715fddb79df4eb7e5c00a998cdac25145923e616f825259f0184b2cbc1896c`.

## Preflight findings and repairs

The completed old-run trace/provider copies were reverified against immutable archives and evicted from the VM. This reclaimed1,407,374,373logical bytes. The project's redundant HF download cache was also removed after verifying all84cached immutable revisions still exist remotely. That cache represented425,451,793bytes. No checkpoint or original AMD result was deleted.

Both scorer services completed24fixed checks. All32empty/irrelevant presentations scored0. Fifteen of16reference presentations scored7. The remaining reference scored4in one service and7in the other under the exact same request. Its text asserts two central overlap estimates as supplied, although the problem requires deriving them. The4-point assessment is defensible, while4versus5depends on ownership of the final Markov item. The7-point assessment missed the gap. Both provider receipts and grades remain intact. No prompt, model or valid score was changed. The runner's strict reference ceiling was repaired to match the approved plan's explicit warning policy. A reference warning requires a matching manual audit before submission. Negative controls and scoring schema remain strict.

The first background supervisors lacked the shell's executable PATH. They could not invoke`workstate`; the completion observer would likewise lack`codex`. Only those four affected owned monitoring processes were replaced with explicit PATH. Both scorer services, both tunnels and both GPU jobs stayed intact. The current supervisor and completion unit names end`-path-v2.service`. Current process receipts hold their exact units and PIDs. Historical errors remain saved. New heartbeats advanced beyond those errors, both PENDING transitions committed successfully, and all required executables were verified available.

Validation:51focused CPU unittest cases,9notification pytest cases and Ruff pass. The user-level pytest configuration's missing optional plugin produces a nonfatal warning only. Earlier failed runner attempts and original judgments remain recorded.

## Quiet waiting and finalization

Each run has a live deterministic screen supervisor, owned loopback scorer/tunnel, pending-capacity review, start notification and completion observer. The completion observer reads the existing monitor heartbeat and adds no scheduler polling. Both hooks target the owning thread. While queued, end foreground polling. On allocation, inspect actual original/restored tensor publications, real grades, GPU memory, source weights and zero optimizer updates. Arm the next two-hour active-run review as needed.

At termination, let the existing supervisor finish synchronization, zero-update/no-save checks and immutable result archival. Do not infer an optimizer update from the restored source's23historical updates. No new model checkpoint should be saved. Both run archives must contain all generated answers and actual grade receipts.

Once both arms finish, implement the frozen[120-question comparison](PLAN_HELDOUT_4B_20261205.md). The old`compare_screens.py`requires12development questions and **does not implement this test**. Use the paired paper-cluster bootstrap stratified by conference,10000draws,seed20261205. Report mean normalized credit, full-credit answer rate, any-full-credit question fraction, mean best-of-eight credit, caps and lengths. Preserve the reference-control warning in the report. Review seeded raw examples and publish a separate evaluation run in`geney/tcs-async-rl`, with completed-training-update coordinates0and23. Keep the completed training history unchanged.

[Live queue/service verification](evidence/heldout120_queue_supervision_20261205.json). [PATH repair](evidence/heldout120_monitor_path_repair_20261205.json). [Reference-control audit](evidence/heldout120_reference_control_audit_20261205.json). [Storage receipts](evidence/group8_verified_cache_eviction_20261205.json). [User authorization and RL deferral](evidence/heldout120_and_filtered_rl_authorization_20261205.json).

## Allocation startup review,09:49–09:52UTC

Both jobs are RUNNING. Original weights passed the actual HF comparison across three engines,1416tensor records per engine. The trained arm restored actual checkpoint22, with two verified publications matching the source and its8,359,339-byte inherited event prefix. Neither arm recorded any new optimizer update.

The first48completed original-weight answers were each checked against their actual provider receipts. Thirty-two scored0and16scored1, across nine questions. There were no judge transport errors. These completion-biased startup counts are not a test-performance estimate. A seeded startup proof received0for incorrectly claiming that bounded VCdimension bounds the fractional hitting-set optimum. Its actual verdict matches the supplied common-mistake rubric. The trained-arm snapshot preceded its first completed answer.

The six original rollout GPUs used about199GBof309GBper device. Startup warnings were traced to a timed-out tilelang git metadata probe, optional SGLang garbage-collector warmup requests before listeners were ready, and Ray's shared-filesystem fullness warning. Subsequent actual weight checks and decoded/graded answers establish that model startup continued. Shared scratch was only113.8MBabove the conservative allocation guard, so continue disk checks. Do not weaken that guard or restart healthy engines.

The frozen120-question analysis is now implemented in`heldout_comparison.py`, with four CPU tests for paired paper blocks, conference strata, question weighting and corrupt-summary rejection. Its outputs have not been used to tune the test. The separate native training W&B logger remains disabled as planned for zero-update screens. Publish the paired evaluation after completion.

One verified paired-review timer is due11:51:36UTC,06:51:36Eastern. Its heartbeat-based hook adds no scheduler polling and skips when no evaluation is RUNNING. Start/completion hooks remain active. Each next active review must arm a successor. The new RL run remains deferred.

[Original startup evidence and all48grade checks](evidence/heldout120_before_startup_20261205.json). [Checkpoint22startup evidence](evidence/heldout120_after_startup_20261205.json). [Verified two-hour timer and exact reviewed artifact inventories](evidence/heldout120_next_review_20261205.json).

## Original-model completion

Job593972completed successfully in1:36:09. Runtime acceptance verifies all960answers across120questions, zero optimizer updates and no checkpoint save. Original HF equality and all three engine publications passed. All owned baseline scorer, tunnel, supervisor and completion units have closed.

Mean rubric credit is4.5238%, or0.316667/7. No answer earned7/7. Seventy-one answers reached the90kcap. Score counts0through7are735,160,54,8,3,0,0,0. These are the complete original-weight results, not a before/after comparison.

The existing supervisor uploaded and verified5238files,1,552,090,465bytes, at immutable HF commit`2339cbff61e1e7e2ef8ebc28526023f0cf03127f`, prefix`miles/heldout120-4b-before-v1`. The trained arm remained RUNNING. Its existing completion hook and the06:51Eastern paired-review timer remain responsible for the next wake. No further GPU job was submitted.

[Terminal validation and archive receipt](evidence/heldout120_before_terminal_20261205.json). The result packager and separate W&B publisher are prepared as`heldout_report.py`and`heldout_wandb.py`. Require both immutable arm archives before packaging. Inspect all16frozen raw examples, add a human report and raw-proof review, archive the comparison, then publish W&B and verify its two coordinates0and23. Do not report a matched difference from incomplete answers.


## Final paired evaluation closure

Both593972and593973completed with exit0:0. The runtime checks establish960answers per arm,120questions, eight answers each, zero new optimizer updates and no checkpoint saves. Original HF equality and checkpoint22’s three-engine source match passed. Total runtime was26.24GPUhours. All eight owned VM scorer/tunnel/supervisor/completion units exited. The paired-review timer is inactive. No GPU job was submitted during finalization.

The trained arm’s immutable result archive is`841a67332d53368578c13ee43174a5fbb7be4cf7`,5265verified files/1,631,337,177bytes. The original arm remains at`2339cbff61e1e7e2ef8ebc28526023f0cf03127f`,5238files/1,552,090,465bytes. Both preserve full native logs, all transcripts and original provider grades.

The frozen paper-cluster bootstrap and1920answer/provider checks are complete. All16seeded full proof answers and original decisions were read. The raw review preserves the connectivity counterexample, conditional-credit inconsistency, spin-glass reference warning and observed literal-newline misparse. Scores and prompts remain unchanged. The scientific comparison archive is`ae2515fe23f89f5d04a7c8a8d677f2def5630e74`,36verified files/38,998,011bytes. Its final receipt-enriched snapshot is`bb3a92aa06ba33f9371a858adcd72b54f67a4642`,42verified files/39,006,323bytes.

W&B`geney/tcs-async-rl/tcs-heldout120-4b-matched-20261205`is finished. Exact history readback confirms only two evaluation points at completed-training-update coordinates0and23. Download hashes match all five evidence files. Six figure hashes and remote files match, and the complete sampling configuration matches its pinned source. The first media upload lacked Pillow after scalar synchronization. Recovery installed Pillow, verified the two existing rows, then resumed only evidence uploads. No scalar rows were duplicated and no training history was written. One early attachment metadata readback was transiently incomplete. The final readback passed.

[Standalone scientific report](RESULTS_HELDOUT_4B_20261205.md). [Both terminal receipts](evidence/heldout120_both_terminal_20261205.json). [Final immutable publication and W&B verification](evidence/heldout120_publication_complete_20261205.json). [Raw findings and exact statistics](evidence/heldout120_matched_results_20261205.json).

The user deferred the new RL goal until evaluation. No hard-inclusive or static7/7-exclusion run is queued. Any future training must exclude the entire FOCS/STOC2026cohorts, rather than only these120questions.
