# Token averaging did not establish a clear advantage

Token averaging changed mean GSM8K development accuracy by +0.52 percentage points for GRPO and +0.26 for CISPO. Both paired-seed uncertainty intervals include zero. This compares two ways to aggregate token losses during training.

Twelve fresh Qwen2.5-0.5B-Instruct policies trained on 7,217 GSM8K questions. Each loss and reducer used three training seeds. Each update contained 32 prompt draws and eight answers per draw, batch 256, with learning rate 1e-6. Each allocation used one MI350 for about 28 minutes. GRPO means group relative policy optimization. CISPO means clipped importance sampling policy optimization.

Response averaging first averages token losses within each answer. Token averaging gives every supervised token equal weight. Actual native arguments confirmed both reducers. All runs used group standardization, temperature 1 and a 1,024-token response limit. Neither KL divergence nor entropy carried a training penalty or bonus. Both were measured.

The common initial policy scored 173/256, or 67.6%. Two fresh reference engines matched every full token sequence and correctness verdict. Saved policies restored with identical parameter checksums and performed zero new updates during measurement.

| Seed | GRPO response | GRPO token | CISPO response | CISPO token |
|---|---:|---:|---:|---:|
|1701|184|180|180|187|
|1702|179|188|186|189|
|1703|185|184|189|181|

Entries count correct answers out of the same 256 development questions. The 95% observed paired-seed intervals for token minus response averaging are −1.56 to +3.52 points for GRPO and −3.13 to +2.73 for CISPO. All four planned contrasts have Holm-adjusted permutation p=1. Three seeds, reused development data and one cold engine per learned policy limit precision. The official test remained unread.

Compiler initialization counted toward allocation time. Runs completed 96–149 updates. All twelve raw training-accuracy curves rose between their first and last 20-update windows. Mean-centered rewards remain near zero by construction. They are not the raw success rate.

We read 48 response records from 24 sampled correction/regression pairs across 13 questions. One correction divides 16 remaining laundry ounces by four ounces per item: 16 becomes 4. One regression reverses an age difference: 60 becomes 80. Final grades match benchmark labels. Correct numbers do not certify every reasoning step.

[Plots, full answers, intervals and configurations](https://huggingface.co/datasets/3N3G/internalization-runs/tree/ca9d94f31d88e90d008afb0f7051562a81c9c432/miles/toy-gsm-reducer-comparison-v1) · [Separate entropy, divergence, return and cap plots](https://huggingface.co/datasets/3N3G/internalization-runs/tree/65ab21bdef2d7dfe4c59326543cbbcbf43ff3389/miles/toy-gsm-reducer-native-diagnostics-v1) · [Plan](PLAN_TOY_GSM_TOKEN_MEAN_REPLICATION_20261129.md)
