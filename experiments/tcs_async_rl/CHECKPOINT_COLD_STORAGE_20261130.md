# Checkpoint cold storage

The user authorized private Hugging Face checkpoint backups on November 30.
This supersedes the previous default that excluded checkpoint weights from uploads.
The ordinary `push-run` result uploader still excludes weights. Use the separate backup path below.

The first local deletion is limited to `easy-overfit-v9/checkpoints/iter_0000024` on AMD.
The user explicitly answered, “Delete only the old iteration-24 checkpoint,” then requested Hugging Face storage before local removal.
Preserve every other checkpoint, including the active iteration-136 source.

## Transfer and verification

- Source root: `/work1/aviralkumar/geney/tcs-async-rl/runs/easy-overfit-v9/checkpoints`.
- Destination: private dataset `3N3G/internalization-runs`, prefix `miles-checkpoints/easy-overfit-v9/checkpoints`.
- Upload the complete source tree, including hidden distributed metadata, tracker, and rollout state.
- Run `checkpoint_backup.py` in a CPU-only AMD `devel` allocation. It does not delete source files.
- Its manifest records each file's length and SHA256. Verification compares these against immutable Hub hashes and a second local read.
- Record the immutable revision and complete verification receipt before local eviction.

Before deleting the one authorized iteration directory, recheck its exact path, lack of symlinks, source tracker, file inventory and hashes.
Check that no active job uses the old checkpoint. Preserve the parent tracker and rollout-state directories.
Leave a cold-storage receipt beside the tracker so future users know restoration is required.

The manifest includes optimizer and training state. These files are private experiment state, not a public model release.
Do not forward credentials. The AMD CLI uses its existing authenticated session.

## Restoration

Use `hf download 3N3G/internalization-runs --repo-type dataset --revision REVISION --include 'miles-checkpoints/easy-overfit-v9/checkpoints/**' --local-dir STAGING`.
Read `REVISION` from the verified backup receipt.
Verify the restored files against that receipt before restoring the iteration directory to its original AMD path.
The historical launcher configurations remain unchanged.

The GPU run and its monitoring continue independently. Its approved resource limits and save policy remain unchanged.
Record the CPU submission and final backup evidence in the normal job registry.

## First attempt

CPU job 580617 failed after 3 minutes 36 seconds. Hugging Face returned HTTP 403, “Private storage limit reached.”
Its complete manifest contains 55 files and 60,623,529,764 bytes. No checkpoint file was removed.
The results repository alone uses 59,708,610,602 bytes. The account reports a free plan.
The user decision about additional private capacity versus deletion without a backup is recorded in `QUESTIONS.md`.

All eight failure-evidence files, totaling 16,747 bytes, passed immutable archive hash verification:
[failure evidence](https://huggingface.co/datasets/3N3G/internalization-runs/tree/539f99e0cd1b7b2b3c078a51c976fad8b8a7d940/miles/checkpoint-backup-v9-20261130-v1).
The failed upload does not constitute a checkpoint backup.

## User-approved exception and replacement storage

After the quota rejection, the user answered, “Oh I see in that case just delete.”
This permits removal of iteration24 without a remote weight backup. The exact approval is recorded in the evidence directory.
`checkpoint_eviction.py` verifies the complete old manifest before removing that one iteration directory.
It verifies every protected file afterward and leaves an eviction receipt beside the old tracker.
Four CPU tests cover hidden metadata, complete restore state, scoped deletion, changed files, and owner checks.

The user selected CMU Box for future storage. Prepare its CLI connection and test a small upload and restore first.
No additional checkpoint deletion is part of this one-checkpoint exception.

CPU job580685 completed the scoped eviction in2 minutes20 seconds.
It removed exactly60,577,362,474 bytes from iteration24 and verified all51 retained files against their prior hashes.
Shared free space afterward was155,743,948,800 bytes. The active136,124 and108 checkpoint trackers and directories were also checked.
All nine result artifacts, totaling9,361 bytes, passed immutable verification:
[eviction receipt and checks](https://huggingface.co/datasets/3N3G/internalization-runs/tree/069e98dae11d48677e9f4dfa416b89dfcac99f9f/miles/checkpoint24-eviction-20261130-v1).
Iteration24 no longer has a loadable local or remote weight copy. The user explicitly authorized this exception.

The [Box setup record](BOX_STORAGE_20261130.md) contains the successful authorization, capacity check and multipart readback evidence.
