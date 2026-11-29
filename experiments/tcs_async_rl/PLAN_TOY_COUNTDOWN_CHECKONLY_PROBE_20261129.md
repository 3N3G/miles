# Measure solve signal without early abstention

The3B mixed/give-up qualifier's initial greedy screen solved0/32 solvable questions. It gave up on28/32 solvable and8/8 impossible questions. Early stochastic batches also mostly gave up, with no successful checks observed. This does not isolate mathematical capability from the stopping policy.

Probe the fresh original3B policy with check only, using all384 solvable fresh development questions. Draw one temperature1/full-support trajectory per question, matching the training sampler. Keep40 calls, the4096-token trajectory budget,256-token turn limit and exact reward version3. Use the current prompt and pinned model. The official GSM8K test and all supplied Countdown evaluation files remain unused.

This is inference only. Stop the native driver after its initial evaluation, before any optimizer step. The prepared training file is unused. No new checkpoint is needed. Changing both tool availability and sampling diagnoses cold-start feasibility. It does not give a causal estimate of the effect of abstention alone.

Record exact solves by band, valid and invalid calls, caps, lengths, transcripts and actual runtime. Read every successful expression against the exact four-number rules, plus random failures. A few successful trajectories establish available reward signal, not reliable accuracy or learning. If no solves occur, try a separately recorded prompt or easy-band repair before spending long allocations on a main comparison. Keep shaped return separate from solve rate.

Request at most30 minutes on one MI350 GPU, within the original twelve-hour/eight-GPU cap. Retain the completed mixed qualifier, its four-update results and checkpoint. This probe's completed zero-update marker and verified private HF trace archive own its outcome. It may have no W&B training history because it contains no training rows.
