# Optimization check on64 fixed GSM8K questions

Both losses fit this training subset. GRPO improved40→61/64 and CISPO40→62/64. This checks optimization with numerical rewards. It does not measure generalization.

Each fresh Qwen2.5-0.5B-Instruct policy used the same64 questions for training and evaluation. All64 initial response token sequences matched. Training used seed1701, learning rate1e-6,32 prompt draws per update and8 answers per draw. Both used asynchronous generation and the qualified Triton inference mode. Each used one MI350 GPU for about37½ minutes. CISPO required a fresh compiler cache after a separate failure before its first update.

|Loss|Updates|Training answers|Final accuracy|Gain, percentage points|95% paired interval|
|---|---:|---:|---:|---:|---:|
|GRPO|188|48,128|61/64,95.3%|32.8|21.9–45.3|
|CISPO|182|46,592|62/64,96.9%|34.4|23.4–46.9|

Intervals resample these64 training questions. They do not include training-seed uncertainty. The one-answer endpoint difference does not establish a winner.

We audited every accepted training group. Question exposures were93–95 for GRPO and90–92 for CISPO. Updates contained26–32 distinct questions, with median30. Thus nominal32 prompt draws sometimes included repeats.

One remaining salary question received0/752 correct GRPO answers and0/728 CISPO answers. All185 groups for that question had zero reward variation, so they supplied no direct reward gradient. The reference computes `6000*12 + 7800*24 = 259200`. Random failed responses incorrectly applied repeated raises. This observed lack of signal does not prove that future shared learning cannot solve it.

The checker scores boxed final answers. One rewarded TV-cost response matched the reference number despite an incorrect derivation. Answer accuracy therefore does not certify reasoning.

A separate cold reload preserved CISPO's62/64 score and every correctness verdict. All published parameter checksums matched. Only35/64 complete token sequences matched, so strict text replay failed. This confirms the saved policy's answer accuracy on this subset. It does not establish exact numerical repeatability. The [reload evidence](https://huggingface.co/datasets/3N3G/internalization-runs/tree/a6b2d69bf26ce9564c21a4b53d9af168b44d9e98/miles/toy-gsm-overfit64-cispo-cold-reload-v1) includes every response and source checksum. No new optimizer update occurred.

[Time curves and metrics](https://huggingface.co/datasets/3N3G/internalization-runs/tree/87783e30cb61e4c3caf6175720be4ed51d3da494/miles/toy-gsm-overfit64-analysis-v2) · [GRPO question audit](https://huggingface.co/datasets/3N3G/internalization-runs/tree/1b50fc305d13ad213f33a76c40512385f43d0190/miles/toy-gsm-grpo-overfit64-question-audit-v1) · [CISPO question audit](https://huggingface.co/datasets/3N3G/internalization-runs/tree/bd55bbdba4a1f59c655892aa64b27204e76e9e5d/miles/toy-gsm-cispo-overfit64-question-audit-v1) · [Plan](PLAN_TOY_GSM_OVERFIT_20261129.md)
