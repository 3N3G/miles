# Matched learning with reproducible baseline inference

Two qualified AMD engines with different seeds produced identical initial tokens and correctness for all256 development questions. Both scored174/256. Both completed four finite native optimizer updates. These observations qualify deterministic inference with Triton attention for the pinned0.5B model. They do not prove determinism on other models or all inputs.

Run one fresh seed1701 trial per loss with this qualified common inference mode. Keep the successful1e-6 rate,32 questions times eight answers, model, data, reward, sampling support, normalizations, staleness and response budgets unchanged. Request200 updates and at most30 minutes on one MI350 GPU per loss. Preserve all AITER-mode trials, including the still-running two-hour controls and larger-batch screens. Submitted configurations remain immutable.

Measure final-minus-initial development accuracy, paired problem-bootstrap95% intervals with seed20261129, and actual allocated-time curves. Verify initial weight digests and baseline token agreement again. Inspect entropy, reference divergence, rollout mismatch, gradient norms, actual microbatches, response lengths and raw examples. A loss difference remains a single-seed exploratory measurement. Compare timings only with the numerical execution mode made explicit. No official test or paid judge access.

This is a measurement-repair comparison inside the user's original twelve-hour/eight-GPU exploration. New jobs remain subject to the common reservation and absolute-deadline checks. Finalize checkpoint inspection, full W&B readback and every source trace before reporting completion.
