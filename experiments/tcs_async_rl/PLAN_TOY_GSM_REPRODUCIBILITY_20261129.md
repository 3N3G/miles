# Qualify reproducible greedy evaluation

All six initial GSM8K engines had the same parameter-checksum digest,39dc742e03d2bf7e3203ea64144b354d04ef0089f6d8a033a67749c2e86b45c4. Their greedy baselines ranged from164/256 to175/256. Between12 and25 question verdicts differed per pair. These runs used top-k1, AITER attention and no deterministic engine mode. The exact source of variation is unresolved. Do not treat a small between-loss difference as established.

Qualify SGLang's deterministic mode with its supported Triton attention backend on the installed AMD runtime. The installed argument choices include Triton. The newer upstream [ROCm validation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/overrides.py) also constrains supported attention paths and tensor parallelism. Its newer AITER support is absent from this container. Do not assume newer documentation describes our installed code.

Run two fresh four-update GRPO software qualifications with seeds1701 and1702. Each requests at most20 minutes on one MI350 GPU. Keep the existing model,256-question development set,32x8 training batch,1e-6 rate and reward. Change only the inference numerical execution mode and its required attention backend. Training stochastic samples may differ by seed. Initial greedy development responses should match if batch-invariant inference works.

Compare every baseline question's text and correctness across the two engines, plus their initial weight digests. Preserve complete answers and measure raw agreement. Four updates do not establish learning or a loss winner. If qualification fails, retain its exception and do not apply the setting to training. If it succeeds, any subsequent training comparison records this common execution mode and retains the old results.

These two diagnostic jobs are within the original twelve-hour exploration and eight-GPU cap. They do not access the official test or supplied Countdown evaluations. Configurations and source digests are frozen before submission.
