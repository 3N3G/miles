# Verify a saved policy by actual reload

Completed trial checkpoints have been inspected but not reloaded. Test whether the saved state reproduces the published learned policy before relying on checkpoint-based final evaluation.

Load iteration3 from the completed deterministic seed1701 qualifier into a fresh native allocation. Keep the same pinned0.5B architecture, deterministic Triton inference and256 development questions. Reset optimizer/RNG loading for this diagnostic and perform only its initial evaluation. The driver must stop before any new optimizer update, even if accuracy is below the ceiling. No training update or additional model selection is authorized by this diagnostic.

Compare the reloaded engine's parameter digests to the source's final published digests. Compare all greedy response token sequences, numerical verdicts and question IDs to the source's final evaluation,179/256. Require exact token agreement and zero native training rows. Preserve any loading failure and repair it on this same development dataset. The official test and supplied Countdown evaluations remain untouched.

Request at most20 minutes on one MI350 GPU within the original twelve-hour/eight-GPU cap. Preserve the source checkpoint and all configurations. Record actual scheduler outcome, loading evidence, raw answers, exact comparisons and verified private HF upload. This is a software test, not a new learning result. Inference-only runs may have no W&B training history because they contain no optimizer points.
