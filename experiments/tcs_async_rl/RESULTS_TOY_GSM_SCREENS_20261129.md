# Single-seed GSM8K setup screens

A tenfold learning-rate increase degraded both saved policies. Larger batches and regularization did not establish a reliable improvement. These are exploratory screens, with one training seed per setup and noisy native inference.

Twelve fresh Qwen2.5-0.5B-Instruct runs used 7,217 training and 256 reused development questions. Rewards checked boxed numerical answers. The official test remained unread. Each update normally used 32 prompt draws and eight answers per draw. Batch 512 used 64 draws. Both losses used asynchronous scheduling on one MI350 GPU per allocation.

Group relative policy optimization (GRPO) used the clipped PPO loss. Clipped importance sampling policy optimization (CISPO) used a detached clipped importance weight. Base learning rate was 1e-6. Both started with zero entropy bonus and zero Kullback–Leibler (KL) penalty.

| Setup | GRPO initial → final /256 | CISPO initial → final /256 |
|---|---:|---:|
| Original, batch 256 |166 →184|166 →183|
| Learning rate 1e-5 |170 →124|168 →65|
| Batch 512 |165 →184|172 →171|
| Triton attention control |174 →175|174 →179|
| Triton, entropy bonus 0.001 |174 →178|174 →179|
| Triton, KL penalty 0.01 |174 →182|174 →177|

Most allocations lasted about 28 minutes. The higher-rate runs stopped after 15 and 14 minutes when quality deteriorated. That stopping rule was posthoc. Their gradients stayed finite. Final reference KL estimates reached 0.18 and 0.43 nats/token. Entropy increased, so entropy collapse does not explain these two failures.

A randomly sampled high-rate regression first computed 45−(1+10+6)=28 correctly. The trained response then subtracted 17 again and answered 11. Full formatted inputs and sampled correction/regression pairs accompany every table entry.

The regularization rows compare with the Triton control. Their paired-question gain intervals all include zero. Equal initial weights produced different native greedy answers, so small differences remain unresolved. The [three-seed common-reference comparison](RESULTS_TOY_GSM_COMMON_REFERENCE_20261129.md) addresses longer-run loss comparison separately.

[Configurations, intervals, metrics and raw answers](https://huggingface.co/datasets/3N3G/internalization-runs/tree/63d064a289671fbb44120a0add733d42957a177b/miles/toy-gsm-hyperparameter-screen-audit-v1) · [Compact evidence](evidence/toy_gsm_screen_summary_20261129.json)
