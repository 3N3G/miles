# Longer matched GSM8K trajectories

All three seeds improved within the initial30-minute allocations. GRPO gains were18,16 and8 correct answers out of256. CISPO gains were17,18 and15. Mean gains were5.47 and6.51 percentage points. Initial engine weights match, but nondeterministic greedy inference causes baseline variation. These measurements do not establish a loss winner.

Test whether the original1e-6 setting keeps improving with more allocated time. Run one fresh seed1701 trial per loss, each on one MI350 GPU for at most two hours. Keep32 questions times eight answers, full sampling support, the same development questions, reward, normalizations, clipping settings and original AITER inference mode. The separate reproducibility qualifiers do not alter these frozen long trials.

Request2000 optimizer updates, stopping earlier at the allocation save deadline. Reserve five minutes for final evaluation, saving and cleanup. Keep evaluation and checkpoint intervals at20 updates. Add update-direction observations at100,500 and1000 to the existing0,1,10 checks in both arms. These extra forwards are diagnostics, with their cost included in allocated time. Keep all original short-run configurations and results.

The primary comparison is the actual development-accuracy curve against allocated GPU time. Report the final checkpoint, all evaluation points, terminal-minus-baseline paired counts and the predeclared problem-bootstrap interval. Do not choose the best intermediate score as the endpoint. Report entropy, reference divergence, rollout mismatch, gradient norms, varied groups, caps and answer lengths. Inspect random before/after answers and regressions. No official test access or paid judge calls.

This is a single-seed duration screen. Any apparent between-loss difference requires replication and accounting for measured inference variation. Three positive short-run seeds do not prove a sustained upward trajectory. Both jobs stay within the original twelve-hour window and eight-GPU cap. Exact job IDs, checkpoint inventories, raw transcripts, W&B readbacks and immutable result paths belong to the operational registry and per-trial evidence.
