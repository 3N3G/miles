# Cap continuation: bounded replacement operations

Live scheduler and process state belong to the run files and job registry, not this dated record.
The [repair plan](CAP_INFERENCE_REPAIR_20261202.md) owns the failure and its validation.
The [original plan](CAP_PENALTY_RUN_PLAN_20261130.md) owns scientific choices and cumulative bounds.

## Submitted snapshot

- AMD job584201, submitted2026-12-02T14:38:51.028595UTC.
- Source`2fca53762d15929cfcdb67cd575ee9d13b683621`.
- Config[rl_cap_penalty_236_v2.json](rl_cap_penalty_236_v2.json), raw SHA256`c530ea0cadc2288b0c9dcda064e7eb91916d29df6ee74ff81dab7b225024ebf7`.
- VM run`/home/ubuntu/.cache/miles/tcs-async-rl/runs/cap-penalty-236-v2`.
- AMD run`/work1/aviralkumar/geney/tcs-async-rl/runs/cap-penalty-236-v2`.
- Frozen AMD checkout`/work1/aviralkumar/geney/tcs-async-rl/checkouts/cap-penalty-236-v2`.
- Restore source136, including optimizer, scheduler, random-number and rollout/data state.
- Earlier allocation16895 seconds plus requested26280 seconds equals43175, below the43200-second training cap.
  The replacement guard requests a save after23580 seconds, or at the existing22USD/space bounds.

## Managed supervision

Use`miles-cap-penalty-236-v2-supervisor.service`, not the closed first-run unit.
It has unlimited manager runtime and no automatic service restart.
Its process manifest initially records supervisor3145365, scorer3145368, tunnel controller3145607 and guard3145608.
Re-read current manifests before any process action. Session UUID is`01a1ed24-1032-7731-910b-824f484f5f71`.

The scorer uses VM loopback port18500, protocol3, Luna/high and the unchanged236-question identity.
Credentials stay on the VM. The new append-only ledger inherits the exact closed parent prefix.
After the two diagnostic/recovery calls, spent plus conservative reservations total15.5467973USD against25USD.
A valid4/7 saved-answer replay required the existing16384-token judge retry. It is not a new generator sample.

Keep foreground checks through scheduler termination, checkpoint inspection, immutable archives and native W&B verification.
Check manager/guard heartbeat ages, scorer/tunnel health, finite optimizer metrics, actual weight publication and both filesystems.
Also inspect new`score_error` events and the exact fatal log phrase`fully-async rollout worker ended`.
Those checks can reveal a producer failure while the actor still completes its current update.
Do not treat pending-state missing guard observations as a zero-byte disk measurement.

The opt-in driver now synchronizes a completed actor checkpoint after rollout retrieval fails.
It saves rollout/data state first and re-raises the original failure. It does not save a partially failed optimizer step.
This error path has CPU orchestration tests. Real GPU failure-time I/O remains unverified.

At14:43UTC on December2, Slurm reported PENDING/Priority and forecast December3 at12:07UTC.
That forecast is provisional. No training GPU time or optimizer progress is implied by it.
At17:02UTC, the provisional forecast moved to December3 at05:55UTC.
A fresh metadata check found153073598464 free scratch bytes, above the90696450048-byte reserve.
The manager remained active with zero restarts. No optimizer update had started.
At20:01UTC, a fresh UTC scheduler query confirmed the same05:55UTC forecast and Priority reason.
All4 nodes in`mi3508x` were allocated. Scratch had150324269056 free bytes. Helpers remained healthy with zero updates.
At21:42UTC, Slurm still reported PENDING/Priority but returned N/A for the start forecast.
The earlier05:55UTC estimate no longer applies. Scratch had149766254592 free bytes. Helpers remained healthy with zero updates.
The22:12UTC [fallback inventory](evidence/cap_queue_fallback_20261202.json) found both MI300 nodes occupied and one idle MI250 node.
The idle hardware has no qualified long-context training or optimizer-restore layout. The preceding actor snapshot used248.22GiB,
including reservations. This is not a proven minimum active-memory requirement. No GPU or scheduling field changed.
At23:42UTC, Slurm restored a provisional December3 05:56UTC forecast. The job remained PENDING/Priority.
Scratch had148848103424 free bytes. The [requested full-history reconstruction](TCS_HISTORY_OPERATIONS_20261202.md)
completed independently, without training, judge calls or changes to this allocation.

## Superseded before allocation

The user requested group8 and full sampling support on December2, replacing the queued group32 setup.
Only owned pending job584201 was canceled, at2026-12-03T00:19:54UTC.
Slurm reports zero allocation time. No new optimizer update, checkpoint or W&B training point exists.
The manager/scorer/tunnel/guard all closed. The exact ledger remains15.5467973USD spent/reserved.
Its main result archive is`db57566319f602ba461ab1a9022804a151993777`.
The7 [final closure artifacts](https://huggingface.co/datasets/3N3G/internalization-runs/tree/d4c2f2d2fd5f73313bf04d806b41753cc9def2a5/miles/cap-penalty-236-v2-superseded-closure-20261202-v1)
passed immutable verification. The [receipt](evidence/cap_replacement_superseded_20261202.json) preserves process, ledger and scheduler evidence.
This cancellation does not test learning. Do not resubmit this superseded configuration or its old final screen.
Continue with the [new group8 plan](GROUP8_FULL_SUPPORT_PLAN_20261202.md) after its two research choices are answered.

## Evidence and endpoint

All24 prelaunch/recovery artifacts passed immutable verification:
[prelaunch archive](https://huggingface.co/datasets/3N3G/internalization-runs/tree/2093a7b1433aa5325e55e7c16ad8c62c5a969fea/miles/cap-penalty-236-v2-prelaunch-20261202-v1).
The [failed-run closure](evidence/cap_failed_finalization_20261202.json) preserves14 updates, all archives and the failed W&B state.
The [first-attempt report export](evidence/cap_first_attempt_report_archive_20261202.json) preserves the report,
14 native rows and terminal W&B readback. All7 files passed immutable verification.

Do not end supervision at the first successful update. Complete the approved
[fixed final screen](CAP_FINAL_SCREEN_OPERATIONS_20261202.md) if a valid final checkpoint and ledger budget remain.
Use the same12 questions and the prepared paired question-bootstrap intervals. Keep sealed cohorts unread.
