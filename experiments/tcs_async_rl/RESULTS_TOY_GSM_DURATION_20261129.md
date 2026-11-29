# Longer training did not establish a clear additional gain

About 116 minutes versus 28 minutes increased mean development accuracy by 1.30 percentage points for GRPO and 0.26 for CISPO. Both 95% paired-seed bootstrap intervals include zero. These two durations cannot establish a plateau.

Each comparison pairs three training seeds of Qwen2.5-0.5B-Instruct. Both losses trained on 7,217 GSM8K questions, with 32 prompt draws times 8 answers, batch 256 and learning rate 1e-6. GRPO means group relative policy optimization. CISPO means clipped importance sampling policy optimization. Both used response-averaged losses and one MI350 GPU per allocation. The official test remained unread.

All saved policies were evaluated on the same 256 development questions under the qualified common inference setup. Two fresh initial engines matched 256/256 full sequences and correctness verdicts. Every restored policy matched its saved parameter checksums. Each learned policy received one cold evaluation, with zero new updates.

| Training seed | GRPO short → long, correct /256 | CISPO short → long, correct /256 |
|---|---:|---:|
|1701|184 →186|180 →187|
|1702|179 →194|186 →183|
|1703|185 →178|189 →187|

The observed-seed intervals are −2.73 to +5.86 points for GRPO and −1.17 to +2.73 for CISPO. They resample only three paired seeds. The development pool was reused, and this secondary analysis followed inspection of some endpoints.

Allocation time includes initialization, evaluation, compilation and saving. Later long replicas used isolated compiler caches. Long runs also made more update-direction measurements. This comparison includes those operational costs.

A sampled CISPO correction changes rice yield 52.8 to 44 sacks. A sampled regression changes the correct champagne cost 6400 to 400 dollars. We read 24 answers in 12 sampled correction/regression pairs across 10 questions. Their final numerical grades match benchmark labels. This does not certify every reasoning step.

[Full paired intervals, source configurations and raw answers](https://huggingface.co/datasets/3N3G/internalization-runs/tree/46cea3481f241b9085d985f485067c50618b99bb/miles/toy-gsm-duration-analysis-v2) · [Analysis plan](PLAN_TOY_GSM_DURATION_ANALYSIS_20261129.md)
