# Cap-penalty continuation: operational record

The [plan](CAP_PENALTY_RUN_PLAN_20261130.md) and [configuration](rl_cap_penalty_236_v1.json) define this run.
Lifecycle events belong in [jobs.jsonl](jobs.jsonl). `STATUS.md` is generated from the workstream record.

- Submitted AMD job **580308** at `2026-12-01T00:38:45.892438+00:00`.
- Frozen GPU source: `6934aa6ebeedd0eed26cfc525adc4063ffce0ba1`.
- Owner: Codex session `01a1ed24-1032-7731-910b-824f484f5f71`, VM workspace `/home/ubuntu/miles`.
- VM run: `/home/ubuntu/.cache/miles/tcs-async-rl/runs/cap-penalty-236-v1`.
- AMD run: `/work1/aviralkumar/geney/tcs-async-rl/runs/cap-penalty-236-v1`.
- AMD checkout: `/work1/aviralkumar/geney/tcs-async-rl/checkouts/cap-penalty-236-v1`.
- Source checkpoint: `easy-medium-236-v2/checkpoints/iter_0000136`. The first new optimizer coordinate is 137.
- Dedicated VM Python: `/home/ubuntu/.cache/miles/tcs-async-rl/venvs/cap-penalty-236-v1/bin/python`.
- Foreground supervision initially uses tool session `12737`, process 2559699.
  Re-read `supervisor-process.json` and helper manifests before process actions. PIDs are historical observations.
- The supervisor owns scorer, tunnel and resource guard helpers. Its heartbeat is `handoff-state.json`.
- Fresh reference/empty/irrelevant controls passed 7/0/0. Total ledger after controls: $11.5265113 of $25.
- W&B authentication readback succeeded for `geney/tcs-async-rl` on the configured CoreWeave server.
  The new run URL will follow the allocation's actual resolved run ID.

The first supervisor attempt rejected a raw local approval snapshot because it lacked the derived container field.
The raw snapshot was preserved as `approved-config-unresolved.json`.
The corrected local manifest matches `load_configs`; the submitted repository configuration was not changed.
See `approval-snapshot-repair.json` in the run artifacts.

Scratch recovery removed 169 clean, inactive Git checkouts and 5,645 byte-verified pre-grade cache copies.
It preserved every checkpoint, consumed rollout trace, judge receipt and metric.
The generated copies total 4,696,994,882 bytes and retain verified immutable HF backups.
The recovery receipt reports 105,506,541,568 free bytes afterward. Shared filesystem usage can change independently.
The remote cleanup continued after its SSH client timed out; its completed receipt was reconciled before recording success.

All 28 preflight artifacts, totaling 9,966,788 bytes, passed immutable readback verification:
[preflight archive](https://huggingface.co/datasets/3N3G/internalization-runs/tree/260da4bb4829e29385e85e6f8dac7d5ddcfbd8d0/miles/cap-penalty-236-preflight-20261130-v1).

While the job waited, a separate storage-preflight fix passed 15 CPU tests.
Explicit zero-update evaluation now reserves conversion/workspace space without reserving training checkpoint copies.
It does not alter the frozen GPU training source or its save policy. A future final screen must set `evaluation_only=true`.

The user later authorized one additional storage exception after a private HF quota rejection.
See the [cold-storage record](CHECKPOINT_COLD_STORAGE_20261130.md) for the completed iteration24-only eviction and its verified receipt.
The [Box setup record](BOX_STORAGE_20261130.md) owns the replacement archive procedure and successful connection tests.
The frozen cap-run configuration and its current iteration136 source remain unchanged.

At `2026-12-01T12:37Z`, foreground checks detected that tool session `12737` had exited143.
The supervisor and all three helpers had stopped. The GPU job remained PENDING and used no GPU time.
No Python traceback explains that termination. Its external cause is unconfirmed.
The scorer ledger retained all13,024 entries, totaling $11.5265113, with the same SHA256 before and after repair.

The same supervision command now runs under user systemd unit `miles-cap-penalty-236-supervisor.service`.
The first service launch lacked `workstate` on PATH. It was stopped, then restarted with `/home/ubuntu/dotfiles/bin` included.
Two subsequent monitor heartbeats and scorer health checks passed. W&B authenticated from the same service environment.
This moved helper ownership outside the transient tool process group. Foreground assistant supervision continues.
No GPU job, frozen configuration, model, data, objective or budget changed.
See [the repair receipt](evidence/cap_supervision_repair_20261201.json) for exact process identities and validation.
Use `systemctl --user show miles-cap-penalty-236-supervisor.service` for its live state.
