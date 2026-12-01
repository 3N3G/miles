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
