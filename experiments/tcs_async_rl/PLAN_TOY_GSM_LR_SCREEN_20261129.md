# Learning-rate screen within the authorized toy exploration

The first matched seed improved from166/256 to184/256 with GRPO and183/256 with CISPO. Both consumed149 updates in about28 allocated GPU-minutes. These single-seed measurements do not establish a winner. The remaining two seeds are already running.

Test whether a larger update improves learning speed or causes collapse. Run both losses fresh with seed1701 and learning rate1e-5, versus the completed1e-6 controls. Each trial requests200 updates and at most30 minutes on one MI350 GPU. Keep the same training/development rows,32 questions times eight answers, full sampling support, reward, normalizations and asynchronous settings. No official test access or new judge calls.

The first pair had finite gradients, maximum weight age2 and final current/rollout KL estimates below0.001. Entropy fell from0.232 to0.122 nats with GRPO and0.217 to0.101 with CISPO. Higher learning rate may accelerate either learning or concentration. These measurements motivate a bounded screen, not a claim that the previous rate was wrong.

Compare final-minus-baseline development accuracy and equal allocated-time curves against the matching seed/loss control. Report paired problem-bootstrap95% intervals, bootstrap seed20261129, and exact paired counts. Any significance tests join the exploration's Holm correction family. A single seed cannot measure training-seed uncertainty. Do not select a favorable intermediate checkpoint as the final result.

Inspect entropy, reference KL, rollout mismatch, clipping, gradient norms, response lengths, caps and duplicate trajectories. Read randomly selected raw answers. Finite-update and weight-publication checks remain mandatory. Preserve failed or collapsed trials. Replicate only after these results, within the original20:22:26 UTC deadline and eight-GPU cap.

The frozen configurations are toy-gsm-grpo-lr1e5-s1701-v1.json and toy-gsm-cispo-lr1e5-s1701-v1.json. Job IDs and result paths belong to jobs.jsonl.
