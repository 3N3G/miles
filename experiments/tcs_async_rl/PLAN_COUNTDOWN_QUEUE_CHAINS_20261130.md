# Queue the remaining fixed evaluations in eight serial chains

At07:22 UTC, Slurm estimated the already queued reference diagnostic would start at11:24 UTC. Submitting each next job only after a predecessor finishes prevents future jobs from accruing queue priority. This risks missing the existing18:03 UTC repair deadline despite unused GPU time.

Keep the scientific protocol, all submitted configurations and the40 GPU-hour limit unchanged. The new manifest countdown_sampled_jobs_20261130_v3.json preserves every job and assigns the22 unsubmitted development measurements to eight serial chains. Its roots are the seven remaining original v2 reservations and the already submitted reference diagnostic. The completed initial-check job remains finished. No held-out inference is queued before selection.

Each child has Slurm afterok dependencies on both its completed checkpoint source and its chain predecessor. Every chain has equal one-GPU width and no branches. Thus queued descendants cannot overlap ancestors, and eight live chain leaves conservatively reserve at most eight simultaneous physical GPUs. Reject missing parents, dependency omissions, forks, cycles, unequal GPU widths and cross-authorization links. Count every queued job's full walltime against the existing worst-case GPU-time budget. Terminal jobs consume their actual elapsed time.

Queue all remaining declared development jobs now. Observe all parents and descendants. Stop submission on any failure and diagnose it under the standing inference-repair permission. A failed parent blocks its descendants until an explicitly recorded repair. Preserve old scheduling manifests. This changes scheduling only, with no new answers, model parameters, seeds, tasks, sampling settings or reward changes.
