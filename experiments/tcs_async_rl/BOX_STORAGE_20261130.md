# Private checkpoint storage with CMU Box

December8update: the user-approved old iteration136and64AMD copies were removed
after GCS/Box verification. See the [current cleanup record](FLAME_ARCHIVE_20261208.md#approved-cleanup-completed).
The earlier retention statements below describe their original dates.

The user selected Box after the private Hugging Face quota rejected the old checkpoint backup.
This is storage setup, separate from the cap-penalty training run.

Box is connected. The first full checkpoint backup passed all125 file comparisons on December1.
The verified folder is [available in Box](https://app.box.com/folder/442806690204).

## VM installation

- Executable: `/home/ubuntu/.local/bin/rclone`, version `v1.76.0`, Linux ARM64.
- Official archive: `https://github.com/rclone/rclone/releases/download/v1.76.0/rclone-v1.76.0-linux-arm64.zip`.
- Verified release archive SHA256: `ee169016675e23a69d77240565133ff7dbc9b33d16fa8f7053d4af39f1eaeb78`.
- Credential file: `/home/ubuntu/.config/rclone/rclone.conf`. Treat its contents as secret. Do not print or copy them.
- The configuration directory has mode 0700. Verify file mode 0600 after authorization.

The direct download host returned HTTP403. Installation used the official GitHub release and its published checksum instead.

## Browser authorization

The first authorization process started at 2026-12-01 03:44:56 UTC in tool session21035:

`rclone config create cmu-box box config_is_local=true --no-output`

`--no-output` prevents the completed configuration from being printed.
The temporary callback listener binds to VM loopback port53682.
The user opens an SSH tunnel from their laptop:

`ssh -N -L 53682:127.0.0.1:53682 vm`

They then open the session's local authorization URL and sign in with CMU Andrew single sign-on.
The authorization URL is temporary. Regenerate it if the process expires.
Credentials remain on the VM. The setup does not require a token pasted into chat.

## Acceptance checks before checkpoint migration

1. Confirm that the named remote authenticates. Query only account capacity, not unrelated file contents.
2. Check actual available capacity and any per-file upload limit.
3. Upload a small dedicated verification file to a private checkpoint folder.
4. Download it and verify the original SHA256.
5. Record the remote path and readback receipt. Migrate one closed checkpoint with full file-hash verification before further moves.

The active iteration136 checkpoint remains on AMD. No additional local checkpoint deletion is authorized by the iteration24 exception.
Avoid staging an entire checkpoint on the VM. Its free disk cannot hold a60GB copy.

## Sources

- [CMU Box eligibility and1TB individual storage](https://www.cmu.edu/computing/services/comm-collab/collaboration/box/index.html).
- [Rclone Box backend](https://rclone.org/box/).
- [SSH callback setup](https://rclone.org/remote_setup/#configuring-using-ssh-tunnel).
- [Box per-file limits](https://support.box.com/hc/en-us/articles/360043697314-Understand-the-Maximum-File-Size-You-Can-Upload-to-Box).

Public documentation does not establish this user's actual quota or successful CMU authorization. The checks above are required.

## Verified setup

The authorization process received its code at 2026-12-01 03:46:24 UTC and exited successfully.
The callback listener then closed. This explains the browser's unreachable final page.
An authenticated capacity query returned 1,099,511,627,776 bytes total, with 1,099,509,751,889 bytes free before indexing the test uploads.
Credential file mode is0600. No credential value was inspected, printed, or copied.

A64MiB random file passed multipart upload and complete download verification.
Both SHA256 values were `1c2b95218c128e5712011ac02792f87e0fccefbdb4f46fdec6970251f1a0908f`.
The [two verified result artifacts](https://huggingface.co/datasets/3N3G/internalization-runs/tree/79061ef88c0aa4f18a025e594b9afa1b6b70875c/miles/box-storage-check-20261130-v1) contain its plan and readback receipt.
The random binary is a storage test, not a model.

The AMD-to-Box streaming fixture then passed all4 file comparisons, totaling67,108,946 bytes.
It included hidden distributed metadata, a binary shard, a tracker, and rollout state.
The comparison downloaded both source and destination on the fly. It did not stage a checkpoint-sized VM copy.
The receipt rejects empty, incomplete, or error-containing comparison reports.
All six successful streaming-test result files, totaling3,632 bytes, passed [immutable archive verification](https://huggingface.co/datasets/3N3G/internalization-runs/tree/86e3de67c23948ca2445796f72cf24b2f46b623b/miles/box-stream-check-20261130-v3).

Two wrapper failures were fixed before copying any full checkpoint:
the first tried to serialize a `Path` into JSON, and the second combined a pinned file list with incompatible filters.
Paths now serialize as strings. Cache exclusion applies when building the pinned source inventory.
Copy and readback consume that inventory. All three fixture attempt directories remain preserved.

`box_checkpoint_backup.py` implements the streamed copy, full readback, exact file-count check and source-stability check.
It never deletes a source checkpoint. Its first full target is the existing iteration136 source, which stays on AMD for training.

## First full checkpoint backup

The iteration136 tree contains125 files and65,078,410,396 bytes, including optimizer and rollout state.
All125 source/destination comparisons passed with zero differences. The source inventory stayed unchanged.
The operation finished at2026-12-01 05:04:23 UTC and its process exited0.
The AMD source remains present for the queued training job.

The uploaded proof receipt was downloaded separately and matched SHA256
`96d1b270b20638875cc429833e042df324ec9ed536399d50eedcbef8b6ce76a2` across56,399 bytes.
All nine metadata artifacts, totaling141,506 bytes, passed [immutable HF verification](https://huggingface.co/datasets/3N3G/internalization-runs/tree/1e2299580b1fa2a7250d5659d669ad91a28633e5/miles/box-checkpoint136-backup-20261130-v1).
The checkpoint bytes are in Box. This HF prefix contains verification evidence only.

The run used archiver commit `0c17d9139257e73c250569363f594aa5849091e5` and Rclone1.76.0.
Future transfers now set the statistics log level to NOTICE explicitly.
The completed run's default INFO statistics were suppressed by its NOTICE log threshold, so its foreground observer tracked process I/O instead.
This logging correction does not change archive contents or the completed run's source.

## Second full checkpoint backup

The inactive iteration124 tree passed all45 file comparisons on December2.
It contains61,959,830,670 bytes, including optimizer and rollout state.
The source inventory stayed unchanged. The backup receipt was written at06:52:40 UTC.
The completed backup service reported exit0.
At backup completion, both iteration124 and the active iteration136 source remained on AMD.
The backup operation did not delete a local checkpoint.

The [iteration124 backup folder](https://app.box.com/folder/443170703708) contains the checkpoint and its proof receipt.
The separately downloaded receipt matched SHA256
`875d6621dc9f1898c583ab39155115277b4e8594310c2d9654c071843a50ee8d` across20,690 bytes.
All10 metadata artifacts, totaling63,175 bytes, passed [immutable HF verification](https://huggingface.co/datasets/3N3G/internalization-runs/tree/f81cfae7239212804ecfe78a31fb61d617245375/miles/box-checkpoint124-backup-20261202-v1).
HF contains verification evidence only. Checkpoint bytes are in Box.
The backup used archiver commit `7b82d089cdf2aee43fb9933440d2913a827e3e96` and Rclone1.76.0.

The GPU run remained pending during this storage operation.
Its scientific configuration and judge budget did not change.
The [verification record](evidence/box_checkpoint124_backup_20261202.json) records the exact source and receipts.

## Approved local reclamation after the second backup

On December2, the user approved deleting only the four verified iteration124 files from AMD.
The [recorded approval](evidence/checkpoint124_eviction_approval_20261202.json) pins their paths and the separately read-back Box receipt.
This is an explicit exception to the run plan's checkpoint-retention rule.
Active source136, every other checkpoint, the parent tracker and rollout state stay local.

Before deletion, a CPU allocation rehashes the complete source tree against the pinned Box SHA1 values.
The helper also captures source SHA256 values and checks that the inventory stays unchanged.
It rejects a missing backup, a changed receipt, incomplete inventory, changed bytes or extra deletion paths.
After deletion, it rehashes every retained file. The Box copy remains the loadable iteration124 backup.

The scoped deletion removed60,577,362,797 bytes and verified all41 retained files by SHA256.
Shared free space afterward was170,897,887,232 bytes. Source136 stayed present and its before/after size and timestamp checks passed.
All45 Box file IDs, sizes and SHA1 values stayed unchanged in a post-deletion metadata readback.
Iteration124 is now loadable from Box. Its parent tracker and rollout state remain on AMD, with an explicit eviction receipt.
Do not treat that retained tracker as evidence of local loadable weights.

CPU583549 reports FAILED/1:0 because its final reporting wrapper used `datetime.UTC` under an older system Python.
The deletion helper had exited0, and the source136 before/after assertions had passed before this timestamp error.
A read-only reconciliation repaired the report using `datetime.timezone.utc`. The original wrapper and scheduler failure remain preserved.
The deletion was not repeated. No replacement CPU or GPU job was submitted.

All14 evidence files, totaling44,577 bytes, passed [immutable HF readback](https://huggingface.co/datasets/3N3G/internalization-runs/tree/3a49a1c8ed0d08f1d8f40f6abda263c334ef2d65/miles/checkpoint124-eviction-20261202-v1).
The [reconciled result](evidence/checkpoint124_eviction_result_20261202.json) distinguishes successful storage reclamation from the failed reporting wrapper.
GPU580308 remained pending with healthy supervision throughout this operation.
