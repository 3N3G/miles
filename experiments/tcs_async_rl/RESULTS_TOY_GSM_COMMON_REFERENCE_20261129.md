# Three-seed GSM8K comparison with one numerical reference

The saved policies improved mean development accuracy by 5.08 percentage points with GRPO and 4.95 with CISPO. Neither loss is an established winner. This checks learned weights after training, using the same inference setup for every policy.

GRPO means group relative policy optimization. CISPO means clipped importance sampling policy optimization.

Six fresh Qwen2.5-0.5B-Instruct policies trained on 7,217 GSM8K questions. Each update used 32 prompt draws and 8 answers per draw, batch 256, learning rate 1e-6 and exact boxed-answer rewards. Both losses used asynchronous scheduling. Each allocation used one MI350 GPU for about116 minutes, including initialization, evaluation and saving. The official test remained unread.

Two fresh common reference engines matched all 256 full token sequences and correctness verdicts. Both scored 173/256, 67.6%. This numerical reference disables AITER and graph replay, with deterministic Triton attention and BF16 output projection. Each saved policy reloaded with exact parameter checksums. These checks performed zero new optimizer updates. The six learned policies were not each repeated under this new runtime.

| Training seed | GRPO correct /256 | CISPO correct /256 |
|---|---:|---:|
|1701|186|187|
|1702|194|183|
|1703|178|187|

CISPO minus GRPO averaged −0.13 points. Its 95% paired-seed bootstrap interval was −4.30 to +3.52 points. This resamples only three observed seeds. Separate paired-question intervals are plotted for each policy. The reused development pool and numerical runtime change limit generalization claims.

A sampled correction fixes a missed $100 internet bill: 1663 becomes 1563. A sampled regression changes the correct sum 200+160+320=680 into 780. We read 24 responses from 12 sampled correction/regression pairs across 9 questions. Their grades match the benchmark references. Answer accuracy does not certify every reasoning step.

[Plots, full prompts, responses and configurations](https://huggingface.co/datasets/3N3G/internalization-runs/tree/28733df5ca8ebc85725b55477958a3fc8f7eab6e/miles/toy-gsm-reference2-analysis-v1) · [Reference qualification](evidence/toy_gsm_reference2_qualification_20261129.json) · [Review and intervals](evidence/toy_gsm_reference2_analysis_20261129.json) · [W&B](https://forge.coreweave.com/wandb/geney/tcs-async-rl)
