# Open questions

## 2026-12-22 — Bedrock access for the remaining strategy allocation

Can you renew Bedrock access on the VM and tell me when it is ready?
Use the existing local credential file. Do not send any credential in chat.
The [interruption audit](experiments/tcs_async_rl/evidence/strategy_auth_interruption_20261222.json) shows two HTTP 401 responses.
One came from the live judge. The other came from a fresh scorer on a known reference.
I recommend keeping the same judge and rerunning all six controls after renewal.
The alternative is to leave training paused at iteration 54.
This blocks the remaining 521 minutes. No retry or evaluation is queued.

## 2026-12-22 — More VM space for queued strategy training

May I compress the inactive VS Code Server installations 1.149.1, 1.150.0 and 1.151.0 locally?
They occupy about 1.76 GB before compression.
The [second disk check](experiments/tcs_async_rl/evidence/strategy_pending_storage_20261222.json) found 2.23 GB free against the original 2.95 GB reserve.
I recommend rechecking that each version is inactive and verifying a full restore before removing its loose files.
Keep the newest and active versions, settings, user extensions and chats.
The alternative is to leave all versions installed and rely on the existing alerts and early save.
This decision affects only software outside Miles. It does not block monitoring or the submitted job.

The submitted job has since failed on Bedrock access. The next launch needs 2.95 GB free.
After compressing the unused Claude Code binary, the VM had 2.28 GB free.
The two other older Claude versions have running processes. I left them and all chats intact.
The same VS Code compression option above would cover the remaining gap if space stays low.

## 2026-12-05: Balanced development panel for strategy-versus-writing measurement

- Question: use the prepared32-question training-eligible development panel with8answers per question before and after training?
- Concrete proposal:32distinct papers,8questions per medium/hard×strategy/writing stratum,256answers per model. Seed20261205. No outcome-based selection. Both screens use fixed sampling without the training filter.
- Recommendation: use this panel to provide16strategy questions, compared with only5in the previous12-question development panel. It remains development data and does not measure unseen generalization.
- Audit option, December 5, still unselected: use paper-disjoint validation if the target is unseen-paper performance. That requires a new training split. The prepared32-question panel instead measures fitting on training-eligible papers. No split or panel has been silently changed.
- Bounds: preserve12hours of RL on8MI350GPUs, plus up to2hours per before/after screen.128GPUhours maximum across the three phases. Original model and frozen judge/settings remain unchanged.
- Blocks: freezing the new evaluation design. The training dataset and exact-zero/fresh-prompt decisions are already selected.
- Evidence: [full prepared plan](experiments/tcs_async_rl/PLAN_MEDIUM_HARD_GROUP8_20261205.md), [frozen identities and hashes](experiments/tcs_async_rl/evidence/medium_hard_preparation_20261205.json).

## Superseded 2026-12-05: Static exclusion cutoff for initially saturated easy/medium problems

- Question: what fraction of original-model answers scoring7/7counts as mostly perfect? Should unmeasured problems remain eligible, or receive a new baseline screen?
- User response so far: requested the distribution over groups before choosing the cutoff.
- Options: observed full-credit fraction at least75%, at least90%, or100%. Existing original-weight coverage reaches70of236questions. The166unmeasured questions cannot be classified.
- Recommendation: review the distribution before selecting a cutoff. Preserve original weights and the previous training settings. Do not add category weighting implicitly.
- Blocks: freezing the new training subset and submitting the rerun. Counts and plots do not require a new GPU job.
- Evidence: [group distribution and provenance](experiments/tcs_async_rl/figures/initial-group-saturation-20261205/README.md).

## 2026-12-05: Conditional probability credit and literal newline formatting

- Question: should a future validation protocol require the preceding moment bound before awarding its probability-conversion item? Should it normalize literal backslash-n separators in benchmark text?
- Evidence: the held-out tomography pair both falsely claim the donated estimator is low rank. They receive0and1, with the final answer credited for conditional Markov conversion. The final CSP answer explicitly treats a source matrix newline separator as a symbol n. These are score-visible assistant checks, not blind labels.
- Options: preserve the present frozen test scores and document both issues, or specify a separate validation study before any future judge/formatting change.
- Recommendation: preserve this test unchanged. Use a separate validation set for future policy or formatting choices.
- Blocks: interpreting the tomography point as a better proof and any future changed-protocol comparison. It does not block publication of this fixed-protocol held-out evaluation.
- Evidence: [held-out report](experiments/tcs_async_rl/RESULTS_HELDOUT_4B_20261205.md), with the immutable raw-proof packet linked there.

## 2026-12-04: Implicit elementary steps versus explicit strategy requirements

- Question: should the proof-strategy grader accept an elementary independent-representative argument left implicit when the rubric asks for that construction and its current-span justification?
- Evidence: seeded optimizer20 example5224 receives7/7. It states that prescribed full-span factors admit an independent tuple, without giving successive choices. The judge supplies the outside-current-span argument. A strict rubric reading suggests4/7, but the frozen v5 prompt explicitly permits implicit elementary linear algebra. This is a scoring-policy boundary, not a confirmed false-positive judgment. The score was visible during this audit.
- Options: retain the existing elementary-consequence allowance, or require candidate evidence for explicitly requested construction steps and consistently regrade both stored matched screens afterward.
- Recommendation: preserve the current matched grader and both readings. Do not interpret a small score gain as proof improvement without checking the changed answers.
- Blocks: only interpretation of this example and a future stricter-grader comparison. It does not block the queued approved evaluation.
- Evidence: [candidate, original decisions and prompt recheck](experiments/tcs_async_rl/evidence/group8_terminal_judge_counterexample_20261204.json).

## 2026-12-04: Credit for a conditional learning consequence

- Question: does the final learning-guarantee item earn credit when its deterministic reduction is correct but the preceding correlation inequality remains unproved?
- Evidence: the randomly selected medium answer2584 receives1/7. The assistant's label, frozen before reveal, gives2/7. Both assessments reject all four central proof items. The one-point difference concerns the output range, positive parameter regime and probability0.99 consequence. The assistant recorded medium confidence for this item before reveal.
- Options: award independent credit for the correct conditional consequence, or require the preceding inequality before awarding this item's full guarantee.
- Recommendation: retain both assessments and mark this boundary ambiguous. Preserve the accepted v5 judge throughout the matched experiment. Do not treat this point alone as a mathematical improvement.
- Blocks: interpreting this item's one-point fluctuations. It does not block the current run, two-hour reviews or the approved final screen.
- Evidence: [third review](experiments/tcs_async_rl/evidence/group8_review03_20261204.json) and [prereveal label](experiments/tcs_async_rl/evidence/group8_review03_blind_label_20261204.json). The exact final answer and provider receipt remain in the private run archive.

## 2026-12-02: Implicit singleton encoding in a protocol proof

- Question: does a joint index encoding earn its two-point item when the same construction covers κ=1 without naming it separately?
- Evidence: uniform sample4540 gives a joint integer encoding, the sharp ceiling and a local simulation. The local label was7/7 before reveal, with a possible5/7 boundary reading recorded. Luna assigns5/7 solely because the candidate does not explicitly name κ=1. With κ=1, its lexicographical encoding has one vector and its displayed bit count is zero.
- Options: accept that singleton case as covered by the general construction, or require a separate explicit statement for this rubric item.
- Recommendation: mark the two-point difference ambiguous. Do not treat it alone as a mathematical-quality difference. Preserve the frozen grade and both assessments.
- Blocks: interpreting this item's score changes as proof improvement. It does not block the already approved cap continuation or fixed-grader screen. No prompt, reward, data or hyperparameter change was made.
- Evidence record: [hour03 audit](experiments/tcs_async_rl/evidence/cap_hour03_20261202.json). The exact candidate, prereveal label and original provider receipt are preserved in its private archive.


## 2026-11-24: Implicit monotonicity in an auction proof

- Question: does the auction payment item require an explicit single-bidder monotonicity argument when the candidate states the correct formula?
- Evidence: live answer`online-60c80dfdae4e9ed725022908` receives5/7. Its payment formulas and final cancellation are correct. It omits the monotonicity explanation and makes an unused false claim that every valid allocation covers all items.
- Options: accept the formula as a direct elementary consequence of the supplied assumptions, or require the named monotonicity step for this two-point item.
- Recommendation: mark this case ambiguous. The qualified prompt accepts direct elementary consequences, while the original rubric names the monotonicity step. Preserve its actual grade and do not count it alone as genuine mathematical variation.
- Blocks: interpreting this particular two-point score difference as a proof-quality difference. It does not block the approved fixed-grader screen or an inclusion decision supported by unambiguous medium examples.
- Permission handling: prompt wording changes remain authorized, but one ambiguous example does not itself invalidate the passing frozen-answer gate. Keep the current recipe fixed while the full screen is inspected.

## 2026-11-22: Storage for a bounded continuation after the two-hour backfill slot

- Question: may the replacement's intermediate checkpoint be removed only after a newer continuation checkpoint is atomically saved and verified?
- Evidence: the 23:13 UTC snapshot has 95.7 GB shared free space. Each checkpoint is 60.6 GB. A separate continuation would need two new checkpoint copies during a save while keeping its source, creating a 25.4 GB shortfall before a reserve. The current job fits its own save peaks.
- Options: retain original protected checkpoints and all results, but remove only the replacement source checkpoint after the first newer checkpoint is verified; or preserve every job's source checkpoint and wait for more filesystem space.
- Recommendation: allow the former under the existing one-latest-checkpoint policy for this logical continuation. Preserve original iteration 64, the earlier protected checkpoint, every used config, metric and rollout.
- Blocks: only an additional remaining-budget allocation if space stays below its safe peak. It does not block the current running job.
- Status: withdrawn at 23:54 UTC. `experiments/tcs_async_rl/CHECKPOINT_STORAGE_REPAIR_20261122.md` validates one final-or-deadline checkpoint without deleting any source. No user answer or deletion approval is inferred.
- Permission basis: the approved `experiments/tcs_async_rl/JUDGE_REPAIR_RESUME_PLAN_20261122.md` says “Preserve all old prompts, configurations, grades, and checkpoints.” Deleting this intermediate source requires an explicit exception.

## 2026-11-18: Output-head precision

- Question: enable FP32 logits on both trainer and rollout engine for learning?
- Options: qualify and select matched FP32 logits, or retain model-dtype logits after measuring numerical mismatch.
- Recommendation: test existing FP32 paths on AMD and compare fixed-weight probabilities before selecting.
- Blocks: final precision flags. FP32 is implemented but not selected by the current proposal.
- Status: evidence and existing GPU checks are documented in `experiments/tcs_async_rl/RUNTIME_READINESS.md`.

## 2026-11-18: Thinking text passed to the grader

- Question: grade only the final answer, or also the generated thinking text?
- Options: final answer only, or full generated text.
- Recommendation: final answer only, with explicit handling of unfinished thinking and truncated output.
- Blocks: the production adapter's extraction policy and calibration packet.
- Status: the approved diagnostic extracts the final answer and leaves unfinished thinking ungraded.
  The online Miles adapter still needs review before learning.

## 2026-11-18: Development split

- Question: reserve which eligible papers for development?
- Options: reserve development papers within the ten eligible cohorts, or use training diagnostics only.
- Recommendation: reserve development papers. Review a small human-labeled judge packet before training.
  Use a second provider for independent assessment. Do not infer proof correctness from judge agreement.
- Blocks: the experiment's development manifest and checkpoint-selection rule.
- Status: the supplied seven-point rubrics and Luna/Gemini provider roles are selected. No development split is implemented.

## 2026-11-18: Flame host key after repair

- Question: does the repaired login host have ED25519 fingerprint
  `SHA256:A7VaRWl2lzXVUdArY/+N+Ob9K+Q0hzomXTFlyqC7x8A`?
- Evidence: the Cloud API reports the login VM RUNNING. IAP reaches its SSH server, but host-key verification fails.
  The authenticated Cloud API denies guest-attribute and serial-output access, so those checks cannot verify the key.
- Options: verify the fingerprint through an administrator or trusted console and update this host's entry,
  or leave the saved entry unchanged while using AMD.
- Recommendation: verify the fingerprint before updating the saved host key. Keep strict host checking enabled.
- Blocks: reading current Flame GPU inventory and using its login host. AMD preparation continues.
- Status: rechecked on 2026-11-20. The same ED25519 fingerprint still fails verification.
  No saved host key was changed. Evidence: `experiments/tcs_async_rl/evidence/flame_access_20261120.json`.
  Rechecked on 2026-11-22 while AMD job 538647 was queued. The same mismatch remains.
  Asked for a trusted fingerprint check before inspecting fallback capacity. AMD supervision continues independently.
  Evidence: `experiments/tcs_async_rl/evidence/flame_fallback_reachability_20261122.json`.
  Rechecked on 2026-11-29 during the toy RL exploration. The same unverified fingerprint remains.
  No host entry changed. AMD experiments continue within the existing authorization.

## 2026-11-18: Gemini backup access

- Question: does Gemini use a direct Google API credential or a different provider endpoint?
- Options: repair direct Google access, or provide the intended endpoint configuration without credential values.
- Recommendation: validate the intended route before relying on Gemini as an independent judge.
- Blocks: backup/independent-provider validation, not the approved GPU generation or provisional Luna grading.
- Status: rechecked on 2026-11-20. Google returns HTTP 401 `UNAUTHENTICATED` using the file's Gemini assignment.
  No alternate `GOOGLE_API_KEY` assignment exists. No Gemini generation request was sent.
  Evidence: `experiments/tcs_async_rl/evidence/gemini_backup_diagnostic_20261120.json`.

## 2026-11-20: Judge calibration evidence

- Question: what human scores should be assigned to the saved calibration examples before interpreting learning results?
- Evidence: three saved calls gave the same supplied reference scores below seven. Independent local checks
  reject their stated geometric or algebraic objections. Original candidate scores remain unchanged.
- Options: human-label the saved packet and audit independent-provider agreement, or retain provisional runtime-only grading.
- Recommendation: complete calibration before drawing learning conclusions. Inspect paired-reference verdicts and awarded candidate criteria.
- Blocks: interpreting rewards as proof correctness and making learning claims. This does not add a new approval requirement
  to the already authorized provisional two-update runtime check.
- Status: the read-only receipt audit is in `experiments/tcs_async_rl/evidence/judge_reference_audit_20261120.json`.
  No new judge calls or score corrections were made. Gemini access remains unverified.
  The 2026-11-21 easy-run audit found different candidate scores between swapped calls for 215/864 consumed answers.
  Two pairs give the supplied reference six instead of seven points. These are not human agreement estimates.
  See `experiments/tcs_async_rl/RL_NOISE_AUDIT_20261121.md`. Original grades remain unchanged.
  A [new blinded packet](https://huggingface.co/datasets/3N3G/internalization-runs/blob/ae47d47f23c9bb54aa773b53f06d059389ad9870/miles/easy-overfit-v9-human-review-20261122-final/README.md)
  contains ten seeded training answers across nine questions and 43 binary rubric items.
  Both anonymous answers need labels. No new inference or judge call was used. Human agreement remains unmeasured.

## 2026-11-20: Dataset-wide RL feasibility versus software qualification

- Question: should the next proposed check measure representative reward coverage before choosing a corpus RL setup?
- Evidence at the original efficiency concern: one unique hard question had generated answers.
  Its two latest groups had constant zero scores and cost 3,410,866 generated tokens in total.
  The subsequent preselected easy question has 15 positive grades, 13 zeros and four capped missing finals.
  Medium completed with 28 zero grades and four missing finals. Its automatic RL handoff stopped.
  One question per difficulty cannot estimate coverage or determine corpus sampling weights.
- Options: retain the two-question software check, propose a representative eligible-question baseline,
  or propose a different initialization such as a stronger model or supervised warm-start.
- Recommendation: measure representative per-question reward variation and token cost with calibrated judgments first.
  A single qualifying question would establish software feasibility, not efficient corpus learning.
- Blocks: choosing the corpus-scale training setup. No new model, data, reward, token limit or GPU job is approved here.
- Status: the user raised this efficiency concern. Calculations and assumptions are in
  `experiments/tcs_async_rl/evidence/rl_signal_efficiency_20261120.json`.
  On 2026-11-20 the user asked how medium would inform the RL problem distribution.
  These checks can inform the starting difficulty and the prompt for the bounded runtime check.
  No easy/medium corpus mixture or adaptive sampling rule has been selected.
  A proposed broader screen would measure real within-question reward variation, completion, judge reliability and token cost
  on preselected questions across difficulties and papers before choosing weights. That screen is not yet approved.
  On 2026-11-21 the user chose easy-only RL. A checksum-verified recount found 20 easy questions across 17 papers,
  comprising 12 proof-writing and eight proof-strategy questions. This selects the difficulty subset.
  The later user reply selects 40 updates within four hours on eight GPUs. A separate development split remains unspecified.
  No broader screening job was submitted.

# Answered questions

## 2026-11-30: Backup quota exception and Box selection

- Question: preserve iteration24 until private storage increases, or delete this one obsolete checkpoint without a backup?
- Answer after the HTTP403 backup rejection: “Oh I see in that case just delete.” This waives the remote-backup condition for iteration24 only.
- The user then selected Box for future long-term storage and asked how to sign in. Prepare CLI access and require a verified upload and restore before further checkpoint migration.
- Preserve the current iteration136 source, every other checkpoint, the old tracker and all rollout-state files.
- The exact exception is saved in `experiments/tcs_async_rl/evidence/checkpoint24_eviction_approval_20261130.json`.

## 2026-11-30: AMD checkpoint space and Hugging Face backups

- Question: may the obsolete `easy-overfit-v9/checkpoints/iter_0000024` checkpoint be removed to recover 60.6 GB?
- Answer: “Delete only the old iteration-24 checkpoint.” The user then added, “also old checkpoints can go in huggingface and then deleted from vm”.
- Action: back up the complete old checkpoint tree to private Hugging Face storage, verify immutable hashes, then remove only the named AMD iteration directory. The current source at iteration 136 and all other checkpoints remain local.
- This is an explicit exception to the older preserve-all-local-checkpoints instruction and the default no-checkpoint-upload policy.
- The [cold-storage record](experiments/tcs_async_rl/CHECKPOINT_COLD_STORAGE_20261130.md) owns the exact paths, verification, and restore procedure. No deletion has occurred at this preparation stage.

## 2026-11-30: Mild TCS length or cap cost

- Question: which cost and normalization should the next TCS experiment use?
- Original request: “we can maybe add a mild length penalty or cap penalty if possible”.
- Answer: “Yep I agree” to the proposed centered cap contribution after quality standardization, bounded by 0.05.
- The [decision record](experiments/tcs_async_rl/CAP_PENALTY_DECISION_20261130.md) owns the exact formula and scope. This is an advantage contribution, not a raw five-percent judge-score deduction.
- The user also asked whether lower reward variance warrants hyperparameter changes. Recorded normalization shows that the relative learning weights do not have half the variance. Keep the optimizer recommendation separate from this approval.
- No new compute allocation was requested or submitted. The [opt-in implementation](experiments/tcs_async_rl/CAP_PENALTY_IMPLEMENTATION_20261130.md) passed CPU checks. A new GPU run still needs a concrete allocation plan.

- 2026-11-21: user approved option 1: actual Luna grades for recorded 90,000-token empty finals.
  Eight actual calls gave all four empty finals zero in both orders. Qualification now has 15 positive and 17 zero rewards.
  Unexpected missing finals and unfinished or invalid judge verdicts remain errors. Original diagnostic grades remain unchanged.
- 2026-11-21: user selected **40 optimizer updates, four-hour limit on eight GPUs** for all 20 easy questions.
  This targets two nominal passes and 1,280 consumed answers. Report actual question coverage and updates.
  Plan: `experiments/tcs_async_rl/EASY_OVERFIT_PLAN_20261121.md`. No separate frozen-policy evaluation was added.

- 2026-11-21: user selected easy-only RL and asked for the subset size.
  Include all 20 eligible easy questions, across 17 papers. They contain 12 proof-writing and eight proof-strategy tasks.
  FOCS 2026 and STOC 2026 remain excluded. Only the previously tested question has measured generation rewards.
  Evidence: `experiments/tcs_async_rl/evidence/easy_subset_count_20261121.json`.
  The later explicit cap-policy and training-budget answers are recorded above.

- 2026-11-20: user requested automatic RL submission and monitoring after the medium diagnostic.
  The durable VM controller is armed from frozen source. It retains the original strict reward gate and bounded two-update plan.
  It does not select a corpus mixture or change the unresolved recorded-cap policy.
  Procedure and evidence are in `experiments/tcs_async_rl/AUTO_HANDOFF.md`.

- 2026-11-20: user logged into W&B on the VM and selected organization `geney-org`.
  Normal SDK authentication succeeded. Its team `geney` resolves to that organization.
  Project creation under the organization entity failed. Creation and metadata lookup under team `geney` succeeded.
  This repo's W&B defaults now select the verified destination in `experiments/tcs_async_rl/WANDB.md`.
  Keep AMD logging offline and upload from the VM. No old runs were moved or provider credentials copied.
  Evidence: `experiments/tcs_async_rl/evidence/wandb_destination_20261120.json`.

- 2026-11-18: user approved a quick AMD inference check of one group.
  Job and immutable input/config/source provenance are recorded in `experiments/tcs_async_rl/jobs.jsonl`.
  User also authorized loading the VM credential file locally and grading the group without displaying or copying values.
- 2026-11-18: enable Qwen thinking and keep Luna at medium effort. User's explicit reply.
  The pinned Qwen template exposes `enable_thinking`, without a high-effort control.
  The proposed config now sets `apply_chat_template_kwargs={"enable_thinking": true}`.
- 2026-11-18: hold out FOCS 2026 and STOC 2026. User's explicit instruction.
  SODA 2026 remains eligible. No held-out Parquet shard was downloaded.
- 2026-11-18: Ian's command is a usage example. Replace settings that do not fit TCS.
  The reference command does not freeze batch sizes, topology, hooks, or experiment-specific settings.
- 2026-11-18: the user created `3N3G/miles`. GitHub metadata confirms its parent is `IanYHWu/miles`.
  Use SSH for VM writes and HTTPS for AMD reads. The user registered the VM's dedicated deploy key.
  SSH read/write access is verified. Preparation commits are pushed and the AMD checkout is synchronized.
  Keep private dataset examples outside the public source repository.
- 2026-11-18: use a 90,000-token solver output cap. User said, "yeah lets do 90k."
  Use the matching planned total context of 98,304 tokens. The judge budget remains separate.
  The 90k option came from Ian's quoted suggestion, not measured Qwen generation lengths.
  This token-budget decision does not authorize GPU submissions or paid judge calls.
- 2026-11-18: work backward from available GPU resources and reuse Ian's relevant settings.
  The resource-based JSON proposes two trainer GPUs, six rollout GPUs, and the original 64x32/global-2048 batch.
  This is a reviewable proposal, not a submitted training run. GPU memory/throughput still needs qualification.
- 2026-11-18: use each dataset question's existing rubric with GPT-6 Luna, and prepare a Gemini backup.
  The user authorized API-key checks. Checks used process environments only and sent no generation requests.
- 2026-11-18: judge key assignments are in `~/.config/api-keys.env` on the VM.
  The initial permission covered assignment-name checks only. Both provider names were present.
  The user later authorized the VM client to load those values locally and grade the group.
  Luna access works. Gemini metadata returned HTTP 401. No credential value was displayed or transferred to AMD.

- 2026-11-20: user authorized continued rollout repair until non-constant real rubric rewards,
  then RL submission and debugging until a run works. The first bounded runtime plan is
  `experiments/tcs_async_rl/RL_SMOKE_PLAN.md`: two updates on the same diagnostic question,
  one eight-GPU node for at most four hours, and a separate $5 judge cap.
  The full-corpus development split and learning horizon remain undecided.
- 2026-11-20: use the already authorized VM credential loader for online Luna scoring during
  the requested RL run. The provider client remains on the VM, reached through a loopback SSH tunnel.
  No provider key is copied to AMD or placed in Ray job arguments.

- 2026-11-20: user approved one preselected easy question, followed by medium if its reward distribution is good,
  then using those results to inform the RL run. The approved sequence is in
  `experiments/tcs_async_rl/EASY_MEDIUM_CHECK_PLAN_20261120.md`.
  This resolves permission to change the diagnostic question. It does not establish corpus-wide feasibility.

## 2026-11-21: Sampling concurrency after native training qualification

- Question: after the first native optimizer update works, should a later attempt use 96 concurrent samples?
- Evidence: the approved 32-sample limit permits one 32-answer group in flight.
  The first group runs on one TP2 engine at about 4,800 generated tokens/second. Two rollout engines are idle.
  `miles/rollout/fully_async_rollout.py:_max_in_flight_groups` floors the sample limit by the group size.
- Options: finish the current bounded pilot at concurrency 32, or approve a replacement at 96 after native training works.
- Recommendation: validate backward computation first, then review 96 to keep three groups active on three engines.
  Keep the optimizer batch, data, reward, model and token limits fixed. Measure memory and actual sample use.
- Blocks: a later throughput change. The current approved pilot continues with its existing 32-sample setting.
- Status: observed during job 536360. No concurrency change or additional throughput job submitted.
  The complete run has 76% actor waiting time and visible decode logs from one engine actor.
  Only seven questions receive a second visit before the time limit. The throughput repair remains a user decision.
  The user requested continued work toward rising rewards. A concrete continuation is ready in
  `experiments/tcs_async_rl/EASY_CONTINUATION_PLAN_20261121.md` and `rl_easy_overfit_v10.draft.json`.
  It resumes the saved 25-update checkpoint for 40 additional updates within four hours on eight MI350 GPUs.
  It preserves the scientific setup and adds observations, with a separate $5 judge cap.
  Approval was requested for that bounded allocation with concurrency 96, or with the existing 32.
  New GPU submission and the concurrency choice are blocked pending that answer. CPU repairs and logging checks continue.

- Answer (2026-11-22 UTC): user approved the recommended 96-answer continuation and hourly detailed supervision.
  The approved snapshot is `experiments/tcs_async_rl/rl_easy_overfit_v10.json`.
  The user authorized repair and rerun for a diagnosed cause, while preserving the bounded scientific setup.

## 2026-11-22: Next step after the approved easy-question continuation

- Question: should the next allocation evaluate frozen checkpoints or continue training, after judge calibration?
- Evidence: the approved 40 new updates completed. Fifteen repeated question means rose from 5.291 to 5.428 out of seven.
  Eleven increased and four decreased. Mean answer length rose 18.2%. Scores differed across judge orders for 338/1,280 answers.
  These are uneven training visits from one seed, without an independent correctness estimate.
  See [the findings](experiments/tcs_async_rl/EASY_CONTINUATION_FINDINGS_20261122.md).
- Options: review the existing ten-example human packet first, approve a frozen-checkpoint comparison on training questions,
  or specify another bounded training continuation. Any evaluation must preserve the sealed FOCS/STOC 2026 split.
- Recommendation: label the existing packet first. Use its agreement results to plan an interpretable checkpoint comparison.
  No new GPU job or paid judge call is needed to review that packet.
- Blocks: the next experiment's design and compute budget. The approved continuation and its final audit are complete.
- Answer (2026-11-22): the user authorized assistant mathematical adjudication, grader-prompt repair, and resuming RL.
  The repaired prompt and diagnostic limits are recorded in `experiments/tcs_async_rl/JUDGE_PROMPT_QUALIFICATION_FINDINGS_20261122.md`.
  The continuation keeps Luna medium, the same model/data/optimizer, and the existing per-run bounds.
  This resolves the immediate next step. It does not supply human calibration labels.

## 2026-11-23: Next stage after the bounded judge-repair continuation

- Question: should the next stage first resolve human rubric labels, or extend training under a separately bounded plan?
- Evidence: [the complete saved-path comparison](experiments/tcs_async_rl/BOUNDED_CONTINUATION_RESULTS_20261123.md) has 14 repeated questions averaging 5.067 → 4.969/7. Six rise, seven fall, and one is unchanged. An unchanged runtime proof receives 2 versus 7 between judge orders. Exact rational-arithmetic justification and implicit one-child recursion remain rubric boundaries.
- Options: hand-label about ten saved cases and adjudicate these boundaries before another training variant; or approve an explicit training extension with a defined question, budget and checkpoint-storage plan.
- Recommendation: resolve human calibration first. Current paired agreement does not measure mathematical accuracy. Keep used prompts, grades and all source checkpoints intact.
- Resource record: the cost guard saved iteration 98, containing 99 total updates, then stopped. Shared estimated judge spend is $4.689/5. Another 60.6 GB checkpoint cannot fit the observed 23.3 GB free capacity while preserving its source. No new allocation was submitted after this stop.
- Blocks: further research-design or reward changes and another GPU allocation. It does not block logging repairs, archival or prompt wording repairs already authorized by the user.
- Answer, 2026-11-23: the user said “Do it” after the proposal to use four problems ×32 answers per optimizer update. The batch change and its run are approved. A new compute/judge limit and safe storage remain to resolve. Human calibration remains pending, and no reliable reward increase has been established.

## 2026-11-23: Resources for the approved four-problem optimizer batch

- Decision already made: the user approved four problem groups ×32 answers, global batch 128. Do not ask again about that batch change.
- Plan: [the concrete run and qualification checks](experiments/tcs_async_rl/MULTIPROBLEM_BATCH_PLAN_20261123.md). Ten proposed updates consume the original pilot's 1,280-answer budget.
- Budget question: approve a new four-hour allocation on eight MI350 GPUs (32 GPU-hours), with a new $5 judge allowance, or prepare without new spend?
- Budget evidence: the old shared allowance has 2,056 eight-GPU allocation seconds (4.5689 GPU-hours) and $0.3105281 left. Its ledger remains unchanged.
- Storage question: arrange at least 84 GB of extra free space while preserving all checkpoints, or explicitly permit removal of the superseded iteration-64 and iteration-84 checkpoint directories after checking retained original iteration 24 and latest iteration 98?
- Exact deletion option: `/work1/aviralkumar/geney/tcs-async-rl/runs/easy-overfit-v12/checkpoints` (60,935,586,232 bytes) and `/work1/aviralkumar/geney/tcs-async-rl/runs/easy-overfit-v15/checkpoints` (61,012,021,875 bytes). Preserve every non-checkpoint result and all used configs. Nothing has been deleted.
- Storage evidence: AMD has 7,597,572,096 free bytes. The unchanged preflight requires 90,696,450,048 bytes, a shortfall of 83,098,877,952 bytes. The whole TCS cache is only 2.9 GB.
- Recommendation: approve the bounded new allowance and arrange sufficient storage while preserving checkpoints. The explicit deletion option is available if preserving those two intermediate states is unnecessary.
- Blocks: only job submission and dependent provider spending. Config preparation, CPU tests and monitoring repairs continue.
- Permission basis: the approved previous plans preserve source checkpoints, and global instructions reserve experiment budgets and destructive actions for the user. Batch approval does not silently reset a nearly spent ledger.
- Answer, 2026-11-23: the user said “these are approved implicitly when I say do it.” The concrete ten-update, four-hour, 32-GPU-hour run and new $5 cap are approved. A fresh AMD check reports 1.27 TB free, so no source checkpoint is deleted. The user also requested durable Hugging Face storage, with bounded VM staging. Existing private Hub authentication works, so no new key is needed.
- Read-only evidence: [current scheduler, inventories and free space](experiments/tcs_async_rl/evidence/multiproblem_resources_20261123.json).

## 2026-11-23: Next step after the four-problem batch test

- Question: prioritize human rubric calibration, a frozen-checkpoint comparison, or a further bounded training continuation?
- Evidence: [the completed four-problem test](experiments/tcs_async_rl/FOUR_PROBLEM_BATCH_RESULTS_20261123.md) has 19 repeated questions averaging 5.752 → 5.776/7. Six rise and thirteen fall. The largest rise coincides with fewer empty capped answers. Judge orders disagree on 177/1,280 answers. This does not measure their mathematical error rate.
- Options: label the existing ten-example blinded packet without new compute; specify a bounded frozen-checkpoint comparison; or specify another bounded training continuation.
- Recommendation: complete human calibration before treating these provisional reward differences as proof improvement. All current-run code, grades and checkpoints remain preserved.
- Blocks: the next research design and spending beyond the completed ten-update, four-hour/$5 plan. It does not block the completed batch change, private artifact storage or routine diagnostic repairs.
- Approval handling: the user's “Do it” approved the concrete four-problem run and its discussed resource choices. Do not request that approval again.
- Answer, 2026-11-24: compare the anonymous two-order recipe with labeled-reference grading by agreement on pre-labeled saved answers. Then screen six easy and six medium questions, followed by up to twelve hours of RL with screening extra. The shared new paid-judge cap is $25. The user delegated agreement thresholds. The [approved plan](experiments/tcs_async_rl/JUDGE_COMPARISON_LONG_RUN_PLAN_20261124.md) owns the exact gates and resource limits.

## 2026-11-24: Next judge step after the two failed comparison gates

- Question: test the fixed repaired reference prompt with Luna high, or resolve the rubric interpretation on ten saved cases first?
- Evidence: fresh pre-labeled answers give paired-medium 29/40 exact agreement and reference-medium 32/40. Both fall below the declared 90% gate. All controls pass. All 444 paid calls settle at $0.4516942, and no GPU job or new solver answer ran.
- Options: [the concrete high-effort comparison](experiments/tcs_async_rl/JUDGE_NEXT_STEP_OPTIONS_20261124.md), bounded by the existing $2 comparison ledger within $25 total; or human review of the prepared interpretation packet without new compute.
- Recommendation: test high effort if another automatic diagnostic is preferred. Otherwise resolve the literal-versus-equivalent-proof interpretation before further reward tuning. Do not claim assistant agreement is human accuracy.
- Blocks: GPU screening and twelve-hour RL submission under the unsuccessful grading gate. The already approved resource limits remain valid and unused.
- Permission basis: the user previously selected “Enable Qwen thinking; keep Luna medium.” The current plan fixes that effort and stops after one failed prompt repair. Prompt changes alone do not authorize a different judge effort.
- Answer, 2026-11-24: “Ok try luna high. If that doesn’t work do some more prompt optimization.” This approves high effort and further prompt repair, superseding the old medium-only and one-repair constraints. The [current protocol](experiments/tcs_async_rl/HIGH_EFFORT_JUDGE_PLAN_20261124.md) preserves the existing budget and fresh-validation requirements.

## 2026-11-24: Judge decision after the final Luna-high prompt validation

- Question: resolve the remaining rubric boundaries by human review, or test a different judge before the approved long run?
- Evidence: the final Luna-high prompt matches 34/40 totals and 96.17% of items. All 132 controls pass. Six total scores disagree, four on audits marked uncertain before calls. The declared 90% total-score gate fails. No labels changed after verdicts.
- Options: review the six saved disagreements with their original rubric items, approve a specified stronger judge and fresh validation, or explicitly revise the reward/qualification protocol before a new experiment.
- Recommendation: human review first. Some discrepancies may be assistant audit errors. Do not lower the gate after observing this packet or use it as fresh validation again.
- Blocks: qualification of a new screen grader, the easy/medium inclusion decision, and the twelve-hour RL submission. Those compute permissions remain approved and unused for RL.
- Completed independent work: 384 screening answers are generated and privately archived. All final-comparison calls are settled at $1.7725486 across the shared $25 budget. All source checkpoints, used prompts and configs remain preserved.
- Details: [standalone findings](experiments/tcs_async_rl/FINAL_LUNA_HIGH_VALIDATION_20261124.md) and [operational evidence](experiments/tcs_async_rl/FINAL_LUNA_HIGH_OPERATIONS_20261124.md).
- Answer, 2026-11-25: the user said “oh i think thats fine actually” and requested the final prompt/setup plus W&B logging and durable transcripts. Keep Luna high and unchanged prompt v5 for review. Preserve its measured 85% agreement and the original failed numeric gate. The current step adds provenance and logging, without new inference or a GPU submission.

## 2026-11-25: Broader training corpus after the small overfit pilot

- Question: use all 236 easy and medium questions, or all 2,519 eligible questions including hard?
- Evidence: the pinned eligible corpus contains 20 easy, 216 medium and 2,283 hard questions. The six medium questions were a diagnostic sample, not the available medium pool. The old 20/26-question candidates carried the small overfit pilot forward.
- User steering: “Wdym selecting. Also there should be much more problems than this”. Broader coverage is requested, but the intended difficulty scope is not yet explicit.
- Options: all 236 easy+medium, or all 2,519 eligible questions. Keep FOCS2026 and STOC2026 sealed in either case.
- Recommendation: all 236 easy+medium for the next bounded run. The small medium screen does not measure the whole medium stratum, and hard questions remain unscreened.
- Blocks: the new training-data manifest and execution snapshot. This is a data-design decision, not a GPU-memory constraint. No existing config, dataset bundle or job was changed.
- Count sources: [pinned inventory](experiments/tcs_async_rl/PLAN.md) and [screen selection provenance](experiments/tcs_async_rl/evidence/difficulty_screen_selection_20261124.json).
- Answer, 2026-11-25: “Try all easy and medium. Think about why the current plots show reward flat. Then launch I give you permission”. Use every one of the236 easy/medium questions and preserve the established12-hour,8-GPU and shared$25 limits.

## 2026-11-26: Exact-reward RL control and compute cap

- Question: approve the prepared Qwen2.5-0.5B GSM8K reference-then-CISPO diagnostic, capped at four total eight-GPU node-hours?
- Options: approve the small-model control with one initial diagnostic seed, or first measure GSM8K headroom with the existing Qwen3.5-4B.
- Recommendation: start with the small-model control because the repo supplies a learning recipe and the 4B may be near ceiling. That ceiling has not been measured.
- Evidence: [concrete plan](experiments/tcs_async_rl/GSM8K_CONTROL_PLAN_20261126.md) and [all-row reward controls](experiments/tcs_async_rl/evidence/gsm8k_control_preparation_20261126.json).
- Blocks: new GPU submissions and the model/budget choice. CPU data preparation and validation are complete. No GPU job has been submitted.

- Answer: approved on 2026-11-26. User: “approved, run it”. One initial seed and four total eight-GPU node-hours cover the reference and conditional CISPO stages.

# Withdrawn questions

## 2026-11-27: GSM8K CISPO resource choice — withdrawn on 2026-11-28

- Question: keep the approved eight-MI350 job queued, or approve a smaller resource variant?
- Evidence: [resource choices](experiments/tcs_async_rl/gsm8k_cispo_resources.proposed_20261127.json). Their test-only queue forecasts are historical snapshots for matching new requests. They are not guarantees or estimates assigned to job 562347. Current observations for that existing job are recorded in the [job registry](experiments/tcs_async_rl/jobs.jsonl). All test-only calls submitted zero jobs.
- Options considered: keep the existing eight-MI350 job, or use one shared MI350 GPU with retract-style pauses. The four-MI210 proposal is withdrawn because the current runtime failed there.
- Correction after checking prior runtime tests: withdraw the four-MI210 recommendation. The exact current image already failed basic tensor operations on MI210 in prior tests. A different vLLM-only image passed, but lacks the training stack. See the [negative runtime evidence](experiments/tcs_async_rl/evidence/gsm8k_mi210_resource_withdrawal_20261128.json). Keep the original eight-MI350 job. A one-MI350 alternative remains available for explicit approval, with colocation and `retract` pauses. The [earlier choices](experiments/tcs_async_rl/evidence/gsm8k_cispo_resource_choices_20261128.json) preserve the historical, now-withdrawn recommendation. No resource variant is approved or submitted.
- Unchanged in either proposed variant: model, data, prompt, reward, optimizer, sampling, four questions x32 answers and250-update maximum. The119-minute request plus34 seconds already used remains within the two-hour arm cap.
- Historical blocker: submitting a resource variant required a decision. The original eight-GPU retry did not depend on that answer. Its predecessor562347 failed before inference after34 seconds. The [validated CLI repair](experiments/tcs_async_rl/evidence/gsm8k_cispo_cli_repair_20261128.json) preserves all scientific settings.
- Permission basis: global AGENTS.md reserves experiment changes and new GPU jobs for the user. Colocation requires `pause_generation_mode=retract` in this framework, so a one-GPU run would change more than the GPU count.
- Final status: closed without a user decision. The original eight-MI350 retry563768 completed all250 updates. No resource variant was approved or submitted. No answer was inferred from the unanswered question.
- Remaining blocker: none for the approved control. Its final report is [here](experiments/tcs_async_rl/RESULTS_GSM8K_CONTROL_20261128.md).

## 2026-12-02: Reclaim the verified Box copy of inactive checkpoint124

- Question: may the four model/optimizer files in `easy-medium-236-v1/checkpoints/iter_0000124` be deleted from AMD after its complete Box backup passed verification?
- Evidence: all45 files/61,959,830,670 bytes in that checkpoint tree passed full source/destination download comparison. The separate proof receipt and all10 HF metadata artifacts also passed readback. The four iteration124 files total60,577,362,797 bytes. Both124 and active source136 remain local.
- Storage observation: at07:18 UTC, shared AMD scratch had111,844,618,240 bytes free. The run reserves90,696,450,048 bytes. Free space has fallen from155.7GB after the earlier approved eviction. The job remains queued and uses no training GPU time.
- Options: remove only the four verified iteration124 files and keep its tracker, rollout state and Box copy; or retain all local checkpoints and let the existing storage guard limit training if space falls further.
- Recommendation: allow the first option. Keep active source136 and all other local checkpoints intact. Validate an exact deletion manifest and preserve the existing evidence.
- Blocks: only this optional storage reclamation. GPU580308 remains submitted and supervised under the unchanged plan.
- Permission basis: `experiments/tcs_async_rl/CAP_PENALTY_RUN_PLAN_20261130.md` says “Preserve consumed rollout traces, all checkpoint directories, judge receipts and metrics.” The previous explicit deletion exception named iteration24 only. No additional deletion is inferred.
- Verification: `experiments/tcs_async_rl/evidence/box_checkpoint124_backup_20261202.json`.
- Answer: “Delete verified old checkpoint124 files.” The user approved this exact exception on December2. Rehash against the pinned Box receipt before deletion.

## 2026-12-02: Initialization and budget for the eight-answer TCS experiment

- Question: start from original Qwen3.5-4B weights or checkpoint136? Use a fresh12-hour RL budget and25USD of new judging, or the remaining existing allowances?
- Options: fresh base weights versus checkpoint136. Fresh budget includes up to2 hours each for baseline and final screens on8 MI350 GPUs. Existing bounds leave7h18m of allocation time,2 hours of final screening and approximately9.45USD of judging.
- Recommendation: original base weights, with a fresh budget. Start easy and medium together. Keep hard excluded until its within-question reward variation is measured.
- Blocks: final initialization, ledger policy, allocation duration and new submissions. CPU preparation and closure of the superseded queued32-answer job continue.
- Authorization already given: group size8, global batch128 or256, top-k disabled, top-p1, temperature1, easy and medium. Target global batch256 after checking accumulation and buffering.

- Answer, 2026-12-03: “original weights. fresh budget of however much you want / need and yeah judging unlimited too”. Use the original pinned weights, a new12-hour RL allocation and up to2 hours per screen. Judging is explicitly uncapped, with its ledger preserved. No further research choice blocks submission.

## 2026-12-04: VM cache clearance before the requested held-out evaluation

- Question: may the agent evict verified VM cache copies from the completed original-weight screen, training run and final screen, and use the same verified-cache policy for the two new evaluations?
- Evidence: 29,647 selected trace/provider-receipt files total1,407,374,373bytes. Every selected copy matches its immutable Hugging Face archive by checksum. The verification-only pass deleted nothing. VM free space is about4.38GB, below the existing5GiBstartup guard. Eviction would raise it to about5.78GB. Original AMD artifacts, protected checkpoint22, reports, scores and immutable archives remain preserved.
- Options: approve this verified-copy eviction, or provide additional VM storage before submitting either evaluation.
- Recommendation: approve verified-copy eviction, retaining the per-file hash and immutable restore receipt.
- Blocks: submission of the two prepared120-question,960-answer evaluation jobs. Code, inputs and CPU checks are complete.
- Permission source: automatic approval review rejected execution, stating: “This executes a script that deletes many local rollout and judging artifacts from completed runs; despite archive checks, the user did not authorize this broader irreversible cache eviction.” This is an approval-review requirement, not a new scientific choice.
- Evidence: [exact verified cache plan](experiments/tcs_async_rl/evidence/group8_verified_cache_plan_20261205.json), [evaluation plan](experiments/tcs_async_rl/PLAN_HELDOUT_4B_20261205.md), and [CPU validation](experiments/tcs_async_rl/evidence/heldout120_cpu_validation_20261205.json).

- Answer on December5: “Yeah evict from vm is ok if a copy is anywhere else. This includes box remember.” Verified surviving copies authorize VM eviction.


## Answered 2026-12-05: Handling1–4point answers in the medium/hard group filter

- User proposal: treat5/7and above as correct and0/7as incorrect. Exclude groups with at least7/8correct or8/8incorrect.
- Question: do scores1–4count as incorrect, or remain partial credit so only eight exact zeros trigger the lower filter?
- Evidence: among56original medium groups, both interpretations reject4near-saturated groups. Exact-zero filtering rejects6lower groups and retains46. Treating every score below5as incorrect rejects35lower groups and retains17. The difference includes28groups with varied partial-credit scores.
- Recommendation: use the threshold for sampling labels only, preserving0–7training rewards. Prefer retaining genuine partial-credit variation unless the researcher intentionally chooses a stricter competence curriculum. A5/7sampling label is not independent verification of a complete proof.
- Blocks: freezing the lower group-rejection predicate. The extra-attempt schedule remains unselected. No new GPU job submitted.
- Evidence: [exact rule comparison](experiments/tcs_async_rl/evidence/medium_hard_five_point_filter_20261205.json).

- User answer: “Yeah I meant only eight exact zeroes”. Scores1–4remain partial credit.


## Answered 2026-12-05: Extra attempts for initially all-zero medium/hard groups

- Question: should the newly requested medium/hard run use adaptive8→16→32answers on an all-zero problem, fixed8and advance, or fixed16for every problem?
- User clarification: “I don't necessarily just mean replacing all-zero groups I mean like maybe something like sampling more if its all-zero?”
- Recommendation: consider bounded8→16→32, retain every attempt in rescued groups, and measure extra-token cost. This changes the fixed-group implementation and training distribution. It is not a proven efficiency improvement.
- Blocks: freezing the sampling design and GPU submission. The user authorized the medium/hard dataset. Old easy-inclusive filtering is superseded.
- Evidence: [concrete proposed plan and code audit](experiments/tcs_async_rl/PLAN_MEDIUM_HARD_ADAPTIVE_20261205.md).

- User answer: “Move to a fresh problem after eight zeros”. No extra sampling on the same problem.

## Answered 2026-12-08: AMD checkpoint-copy eviction for the selected medium/hard run

- Question: may the AMD copies of old iteration136fromeasy-medium-236-v2and iteration64fromeasy-overfit-v12be removed after complete Box byte-readback and source rehash verification?
- Concrete proposal: four files in each iteration directory,121,154,725,400bytes total. Keep all parent trackers/rollout state, explicit eviction receipts, current checkpoint22, every other checkpoint and both complete Box copies.
- Update, December 8: both historical Box backups passed full byte readback. Complete checkpoint trees for22,136and64now also have generation-pinned Flame GCS archives. All225weight-stage files,186.83GB, passed full streamed restore. The AMD file inventories still match. No AMD deletion is authorized or performed.
- Recommendation: approve only the two old iteration copies after the required pre-deletion source rehash. AMD has21.21GBfree versus90.70GBrequired. Reclaiming121.15GBwould give about142.37GBbefore new outputs.
- Why permission is required: the previous explicit AMD deletion exception covered iteration124only and required136to remain local. The later VM-cache permission does not clearly supersede that AMD-specific retention instruction.
- Blocks: GPU submission. The selected sampler, input bundle and launch configuration are prepared.
- Evidence: [exact iteration files](experiments/tcs_async_rl/evidence/medium_hard_amd_eviction_proposal_20261205.json).
- Verified GCS generations and full readback evidence: [completed Flame archives](experiments/tcs_async_rl/evidence/flame_checkpoint_archives_complete_20261208.json).

- Answer, December 8: the user replied “Cool do it then” to the exact request to delete only old AMD136and64, freeing121.15GBand preserving22. This overrides prior136retention only for these named copies.
- Exact approvals: [136](experiments/tcs_async_rl/evidence/checkpoint136_eviction_approval_20261208.json), [64](experiments/tcs_async_rl/evidence/checkpoint64_eviction_approval_20261208.json). Required source rehashes and protected-file checks still apply.
- Execution status: AMD refused new logins for maintenance, expected return16:00EasternDecember8. Nothing was deleted and no cleanup allocation was submitted. A verified owning-thread retry is set for16:05Eastern.
- Completed, December8: CPU601856finished0:0after11m9s. Both exact approved directories were removed,121,154,725,400bytes total. Fresh GCS/Box source hashes and retained-file checks passed. Checkpoint22is unchanged. Free space was142.74GBat final review, above90.70GBrequired. [Verified cleanup and archived receipts](experiments/tcs_async_rl/evidence/approved_checkpoint_cleanup_result_20261208.json). No RL GPU run was submitted.


## 2026-12-13 — Strategy training and launch storage

Should the next 4B pilot train only on proof strategy, drawing half its input pool from questions with previous score variation? The [offline audit](experiments/tcs_async_rl/STRATEGY_EFFICIENCY_20261213.md) found 97 of 156 consumed hard strategy groups topped out at one point. The proposed [plan](experiments/tcs_async_rl/PLAN_STRATEGY_EFFICIENCY_20261213.md) uses 16 questions per update, 8 answers per question, 168 concurrent answers, a fixed 64-paper validation panel and 16 training questions for comparison.

- I recommend one original-weight pilot, retaining the Luna/high v5 judge and its documented limitations. Allow 12 hours on eight MI350 GPUs plus two 2-hour screens. Alternatives include profiling only with unchanged training or leaving the project paused. Approval blocks new training settings, scope-specific judge acceptance and all GPU jobs.
- AMD had 72.80 GB free against 90.70 GB needed. The VM had 4.76 GB against 5.37 GB needed. Recheck both at launch. Wait for space or archive and remove only verified duplicate rollout files. I recommend the latter if space is still short.
- Proposed AMD scope is only top-level `rollout_data/rollout-*.pt` and `rollout_data/rollout-*.jsonl.gz` in four completed runs. They total 26,442,963,907 bytes by file-size inventory. The runs are `easy-medium-236-v1`, `easy-medium-236-v2`, `cap-penalty-236-v1` and `easy-medium-group8-v3`. No checkpoint files, individual answer directories, trackers, or current medium/hard files. Use a CPU-only allocation for hashing. Publish closed originals to Flame and read back every file. Require matching source SHA256s and generation-pinned receipts before any local eviction. Recheck job ownership and active use first.
- The existing VM cache permission covers only verified duplicates. Use previously restored output copies or archive and verify cold results first. Keep evidence needed to reproduce this analysis. Never remove credentials, model weights or unique artifacts.
- The old 32-question panel below was never run. The new pilot proposes a separate validation split for hard strategy. No choice has been applied and no deletion or submission occurred.

Answer on December 13, 2026. “Sounds good.” This covers one strategy pilot and its matched screens. The user asked how transfer connects to the full test. Further training and retesting are separate decisions. Preserve all checkpoints.

## 2026-12-14 — Restoring the API balance for the strategy pilot

The [same reference check](experiments/tcs_async_rl/evidence/strategy_judge_limit_20261214.json) returned `credit_balance_exhausted`. The organization needs prepaid API credit to run the selected judge. I recommend restoring credit and rerunning the fixed controls. Otherwise leave the pilot paused. Training and both screens remain blocked. No GPU job was submitted.

Answer on December 17. The user supplied Bedrock credentials for the same GPT-6 Luna judge. The [provider checks](experiments/tcs_async_rl/evidence/strategy_bedrock_checks_20261217.json) passed all 12 controls. The v5 prompt and high reasoning effort remain fixed. All three phases use this provider.

## 2026-12-17 — VM startup space

The user answered “yeah” to archiving 99 cold DiT result arrays and removing only verified VM copies. All 99 restored hashes matched. The mini-exps archive manifest is in commit 433bb06e and the cleanup receipt in ed5f7ff0. This decision covers no AMD checkpoint.

## Resolved 2026-12-18 — AMD storage for the strategy pilot

The original-weight screen fits. Training needs 90.70 GB. CPU job 618406 rehashed all 136 approved rollout files before removal. Shared scratch had 57.59 GB free afterward, 33.11 GB short of training. Both checkpoints and their trackers remained in place.

December 18. The [baseline and restore checks](experiments/tcs_async_rl/evidence/strategy_before_20261218.json) passed. The staged training file matches its hash. Shared space fell to 49.23 GB, leaving a 41.47 GB shortfall. Both AMD checkpoints remain intact. No training job is queued.

May I also remove only the four AMD model and optimizer files in the December 9 medium/hard iteration 7? This requires a separate decision because the approved plan protects all checkpoints. I recommend verifying fresh hashes against the fully restored Flame generation before removing this 60.58 GB duplicate. Preserve checkpoint 22, all trackers and all other checkpoints. The alternative is to retain every checkpoint and recover space elsewhere or wait. This only blocks training if space still falls short.

Resolution on December 18. Shared space recovered to 362.94 GB. The [training checks](experiments/tcs_async_rl/evidence/strategy_training_preflight_20261218.json) passed. The user requires preservation of every checkpoint. No deletion is needed or authorized.

## Answered 2026-12-18 — Evaluate the strategy checkpoint saved after an interrupted run?

The [strategy pilot](experiments/tcs_async_rl/PLAN_STRATEGY_EFFICIENCY_20261213.md) stopped after 3 hours 43 minutes and 58 seconds. A grade archive failed. The [training audit](experiments/tcs_async_rl/evidence/strategy_terminal_20261219.json) verified 15 optimizer updates and the tracker for iteration 14. The run failed its planned completion checks.

- One option is to stop after verifying the archives and preserve the unused validation screen.
- I recommend allowing the one matched screen on iteration 14 after both archives pass full restore checks. This would test a shorter training exposure. Keep the same 64 validation papers, 16 fitting questions and eight answers each.
- The decision blocks only the screen. No further training or benchmark test is included.

Answer on December 18, 2026. “ok continue with 14” authorizes the matched screen on the shorter run after both full cloud restores. The training failure remains recorded. There is no additional training or benchmark evaluation.

## Answered 2026-12-19 — resume the interrupted strategy pilot

After seeing the matched result, the researcher requested “resume the training”. Continue from iteration 14 within the remaining original budget. Preserve the failed attempt and the matched comparison. See the [continuation amendment](experiments/tcs_async_rl/PLAN_STRATEGY_EFFICIENCY_20261213.md#december-19-continuation-amendment).

## Answered 2026-12-19 — conditional extension of the strategy pilot

“Cool keep it going for up to 24 hours if not plateauing” authorizes more time for this training trajectory. I count the original interrupted run and the current continuation toward 24 hours total. Queue time and the completed screens are separate. No further screen is included. The [operational progress check](experiments/tcs_async_rl/PLAN_STRATEGY_EFFICIENCY_20261213.md#conditional-24-hour-training-budget) uses repeated training questions. The researcher set the budget and condition. I chose the monitoring rule.

## Answered 2026-12-19 — repair and supervise the failed strategy continuation

The researcher requested automatic repairs and continued training while away, allowing batch changes if needed. Keep the cumulative 24-hour ceiling and the existing plateau check. The [repair](experiments/tcs_async_rl/PLAN_STRATEGY_EFFICIENCY_20261213.md#december-19-supervised-repair) changes how the trainer processes tokens. It preserves 16 groups of eight answers per update. No new evaluation is included.

## 2026-12-20 — AMD rollout copies for the last strategy allocation

The researcher answered “cool if theyre backed up delete it” after the [Flame readback](experiments/tcs_async_rl/evidence/strategy_rollout_archive_20261220.json) verified all 8,040 batch files. This [approval](experiments/tcs_async_rl/evidence/strategy_rollout_cleanup_approval_20261220.json) covers only the [14-run inventory](experiments/tcs_async_rl/evidence/strategy_amd_space_proposal_20261220.json) and its staging links. Recheck the pinned generation, active jobs and every source hash. Preserve all checkpoints, trackers, individual answers and grades.

## Answered 2026-12-20 — Space for the repair after AMD 621589

The researcher approved removing only [the AMD copy of medium/hard checkpoint 7](experiments/tcs_async_rl/evidence/checkpoint7_eviction_approval_20261220.json) after verifying its Flame backup. Compare all 15 source hashes. Remove the four iteration files only. Preserve the tracker, rollout state and all other checkpoints. Resume training from verified iteration 54 within the remaining time.

## Resolved 2026-12-20 — Shared space after checkpoint 7 cleanup

The [cleanup](experiments/tcs_async_rl/evidence/checkpoint7_eviction_20261220.json) freed 60.58 GB. During the [checkpoint 54 restore](experiments/tcs_async_rl/evidence/strategy_transport_closure_20261220.json), available shared storage fell from 105.48 GB to 44.63 GB. The cause is unknown. I asked about removing checkpoint 14. Shared space returned to 105.38 GB at 11:18 p.m. Eastern, above the 90.70 GB reserve. No decision is needed. Keep checkpoint 14 and all other remaining checkpoints. There was no further deletion approval.

## Answered 2026-12-21 — Optional VM space for the strategy run

After the [disk alert](experiments/tcs_async_rl/evidence/strategy_pending_storage_20261221.json), the researcher approved compressing two inactive Claude Code versions if all chats stayed intact.
I restored 2.1.332 and 2.1.336 from the local archive and checked both SHA-256 hashes and executable permissions.
I then removed only the two uncompressed copies. All existing transcript files and both running sessions remained in place.
The VM holds the archive and verification record under `~/.local/share/claude-version-backups/20261221/`.
