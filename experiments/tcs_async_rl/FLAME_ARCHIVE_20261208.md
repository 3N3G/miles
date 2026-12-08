# Flame bucket archival, December 8

The user requested saving the outstanding TCS artifacts in the Flame bucket.
This is an archival operation. It does not change the experiment or authorize
checkpoint deletion or a GPU submission.

Publish to `gs://cmu-gpucloud-geney/research-artifacts/miles/` with `push-run`.
Use the historical run IDs for their original checkpoint trees:

| Run | Checkpoint iteration | Original tree bytes | Stage |
| --- | ---: | ---: | --- |
| easy-medium-group8-v3 | 22 | 60,812,784,360 | weights |
| easy-medium-236-v2 | 136 | 65,078,410,396 | weights |
| easy-overfit-v12 | 64 | 60,935,586,232 | weights |

These closed trees total 186,826,780,988 bytes. Include distributed metadata,
the iteration tracker, optimizer state and rollout state. Publish each run's
loading information separately as a `results` stage. Include the original-model
revision and tokenizer reference, resolved arguments and pinned model config.
Do not claim a new GPU loading test. Checkpoint 22 already passed the completed
held-out evaluation's restoration checks.

Also publish the prepared medium/hard input bundle, identity manifest, proposed
configuration, exact judge prompt and pending plan as a `results` stage under
`medium-hard-group8-v1`. Label it as preparation only. No new responses, grades
or updates exist. Its proposed evaluation has not been selected by the user.

The worker streams each large tree from AMD through `push-run`. It checks the
server size and MD5 checksum, then downloads the full generation-pinned tar as
a stream. It verifies the complete tar SHA-256 and every member's byte count,
and records a SHA-256 for every restored member. It checks the member inventory
against the frozen source inventory. No checkpoint-sized VM staging is used.
Preserve source copies and all historical Box/Hugging Face receipts.

The eight CPU tests pass using `pytest --noconftest`. The normal fixture loader
requires optional training dependencies absent on the VM. Ruff passes. A small
real GCS round trip passed, including hidden distributed metadata. Its receipt
is in [the qualification evidence](evidence/gcs_checkpoint_qualification_20261208.json).

Use a single persistent VM worker with an exclusive lock and the existing
owning-thread completion notification. On completion, read the actual receipts,
record them through the job-registry helper, and update the workstream. Report
any failed stage separately. The worker never submits a job or deletes a source.

At the December 8 check, AMD scratch had 21,213,736,960 free bytes. Training
requires 90,696,450,048. Archival does not itself recover local free space.
The selected training run remains unsubmitted. Preserve the current experiment
plan until the pending evaluation and storage decisions are resolved.

## Completion

All seven planned stages completed at 08:49:44 UTC on December 8. The three
weight stages contain 225 files and 186,826,780,988 source bytes. Including the
prepared inputs and loading metadata, the operation preserved 263 files and
186,893,226,115 source bytes. Every stage passed a full streamed restore.
No stage failed. A separate results snapshot preserves the full verification
evidence and also passed restoration.

The closing check independently confirmed each GCS generation and object size,
each recorded restored-file inventory, and the unchanged AMD source inventories.
The worker exited zero and delivered its owning-thread completion notification.
No source was deleted. No GPU job was submitted or loading test repeated.

The [completion evidence](evidence/flame_checkpoint_archives_complete_20261208.json)
owns the generation-pinned receipts for all seven stages and the verification
snapshot. The job registry also records these receipts. Historical Box and
Hugging Face copies remain preserved.

AMD still has 21,213,736,960 free bytes. The user approved deleting the old
iteration136and64copies after this archive completed. Their four-file iteration directories
total 121,154,725,400 bytes. Keep checkpoint22and all other copies protected.
The [open questions](../../QUESTIONS.md) record this decision and the unresolved
development evaluation choice. The selected medium/hard run remains unsubmitted.

The December 8 cleanup approvals are pinned for [136](evidence/checkpoint136_eviction_approval_20261208.json)
and [64](evidence/checkpoint64_eviction_approval_20261208.json). AMD refused
new logins for maintenance at the first execution attempt. No deletion occurred.
The [maintenance handoff](evidence/approved_checkpoint_cleanup_maintenance_20261208.json)
records the verified 16:05 Eastern owning-thread continuation. No new GPU run
is authorized by this cleanup approval.

## Approved cleanup completed

The approved cleanup finished in CPU-only Slurm job601856, exit0:0, after
11minutes9seconds. Fresh SHA-256 values for all210source files matched the
restored GCS copies before either removal. The existing eviction helper also
verified the Box SHA1 values and the exact approved four-file scope per copy.

Only iteration136from`easy-medium-236-v2`and iteration64from`easy-overfit-v12`
were removed. Their eight files total121,154,725,400bytes. Every retained file
in those two roots passed a post-removal SHA-256 check. Checkpoint22's15-file
size, timestamp and inode inventory stayed unchanged. Parent trackers and
rollout state remain, with explicit eviction receipts. A retained tracker for
136or64does not mean that its old weights are still local.

The closing check confirmed both iteration directories are absent, their
eviction receipts exist, all three pinned GCS weights generations survive,
and both Box file-ID/size/SHA1 inventories remain unchanged. Free space at
the closing check was142,744,416,256bytes, above the90,696,450,048-byte
training reserve. Shared free space can change independently of this cleanup.

The [cleanup result](evidence/approved_checkpoint_cleanup_result_20261208.json)
owns the exact verification and generation-pinned cleanup-evidence archive.
All21evidence files also passed upload and streamed restoration. No new GPU
job or RL training was submitted. The evaluation-panel choice remains open.
