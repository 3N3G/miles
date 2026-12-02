# Complete saved training history

The user requested one CoreWeave W&B run from the first update through the latest saved model.
[The stitched run](https://forge.coreweave.com/wandb/geney/tcs-async-rl/runs/tcs-full-history-20261202)
contains137 saved updates from7 source segments. Display coordinates are1–137.
The original optimizer IDs remain0–136 in`audit/optimizer_step`.
The [dedicated workspace](https://forge.coreweave.com/wandb/geney/tcs-async-rl?nw=vxq9u83ptle)
selects only this run. Its7 Return, Policy health and Generation plots explicitly use`history/update`.
Readback verifies137 return points,112 entropy/divergence points and an unchanged original workspace.
Its4 [supplementary artifacts](https://huggingface.co/datasets/3N3G/internalization-runs/tree/10d54deb78b4d97edf43a96676365b55a53a61fe/miles/tcs-full-history-dashboard-20261202-v1)
passed immutable verification. The SDK's URL helper drops the frontend path prefix, so the displayed link derives it from the actual run URL.

The resume metadata owns segment boundaries. Each parent is cut at the checkpoint its child actually loaded.
The first25 points use the single-writer v10 audit of inherited v9 events, rather than the merged original histories.
All137 coordinates and11141 native scalar entries matched the frozen checkpoint136 actor and rollout files.
Both source event files matched their original immutable archive hashes.

Judge changes occur at display update66. Batch size changes at100. Data and judge change at110.
The five attached static plots mark these boundaries and preserve missing early entropy/divergence measurements.
The new run's notes describe the phases. This history does not establish learning from changing training rewards.

Publication readback verified137 rows,14 attached files and unchanged audit histories/states for all7 source runs.
Initial indexing lag resolved by readback-only recovery. No history was resent after the completed upload.
All18 clean export files passed immutable verification:
[archive](https://huggingface.co/datasets/3N3G/internalization-runs/tree/aee4d994129bb6551b9f8f6f55aa69c97ba5198e/miles/tcs-full-history-20261202-export-v1).
The [receipt](evidence/tcs_full_history_20261202.json) owns hashes and counts.

Code`62bba36ca` passed6 CPU tests and Ruff. Reconstruction used zero new GPU jobs, optimizer updates or judge calls.
The clean export excludes SDK caches/logs. Native source events remain in their pinned earlier archive.
The approved GPU continuation remains independently supervised under the [replacement operations](OPERATIONS_CAP_REPAIR_20261202.md).
