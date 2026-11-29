# Descriptive comparison of existing short and long GSM training

Reuse the already trained three-seed response-average policies and their qualified common-reference cold measurements. Compare each original approximately28-minute allocation with its approximately116-minute counterpart. No new training, inference, data, prompts or paid calls. This secondary analysis addresses the user's earlier question about plateauing. It was recorded after inspecting the long endpoints and the first short endpoints, so it is exploratory.

Match loss, training seed, model, exact development questions, answer checker and common inference profile. Verify raw prompts and reference labels. Frozen source configurations differ in maximum updates, finalization reserve and additional update-direction observation points. Report actual allocated times and completed updates. Initialization, evaluation and saving count toward the allocation. This is an equal-hardware allocation comparison, with observation overhead included.

Report short/long counts per seed, paired-question bootstrap intervals and an observed paired-seed bootstrap interval for each loss. Use seed20261129 and10000 resamples. Report no significance test or winner. Two durations cannot establish a learning plateau or an asymptotic limit. The reused development set, one cold engine per learned policy and three seeds limit inference. Preserve all existing reports and link the result from the overview.

## Source inventory clarification

All six pairs have identical actual data-parallel size1, training data hashes, losses, batch settings and learning rates. Later long replicas use isolated TorchInductor/Triton compiler namespaces. Original short replicas use shared compiler caches. Compilation remains included in allocated time. A removed planning estimate of data-parallel size2 never reached the wrapper. Preserve the original plan in the adjacent before_source_inventory snapshot. This is a descriptive budget comparison with operational overhead, not an isolated duration-only intervention.
