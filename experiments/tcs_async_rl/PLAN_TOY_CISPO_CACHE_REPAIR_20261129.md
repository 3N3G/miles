# Retry the training-subset CISPO run with an isolated compiler cache

Job575932 failed before its first optimizer update. Its baseline was40/64 correct. TorchInductor raised FileNotFoundError while opening triton_poi_fused_log_split_sub_0.source under the image/mi3501x shared Triton cache. The raw traceback identifies a missing cached source file. It does not establish whether cross-job contention, stale metadata or another cause removed that file.

Preserve the failed configuration and complete raw evidence. Retry the same experiment as version2 with a fresh per-trial compiler cache namespace. The container helper applies that namespace to Triton and TorchInductor. Keep AITER and the other qualified caches on their existing image/partition paths. Record the actual namespace in the allocation manifest. Keep every shared cache intact for other running jobs. Preserve legacy layout for configurations without the new explicit field.

Keep the same64 training/evaluation questions, original0.5B weights, deterministic Triton inference, seed1701, CISPO settings,32x8 batch,1e-6 learning rate and model-only checkpoint flag. Request the same40-minute one-GPU limit within the original deadline and capacity cap. Cache isolation is a software repair. No scientific hyperparameter changes.

Validate successful compiled forward/backward, finite metrics, actual weight publication and source checkpoint boundaries. Supervise through terminal state and verify W&B and private HF copies. Baseline and any unoptimized prefetched samples from the failed run are not evidence of training. A successful retry would validate this repair on the affected experiment, not prove a universal shared-cache race.
