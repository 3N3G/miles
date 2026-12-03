# Original-weight baseline for eight-answer TCS training

The requested sampler produced nonconstant rewards on all six medium development questions.
This was inference only: 384 answers and zero optimizer updates. It does not show learning.

We evaluated the original pinned Qwen3.5-4B weights on 12 fixed questions, six per difficulty, with 32 answers each.
Thinking was enabled, temperature was 1, top-p was 1, and top-k was disabled.
The output limit was 90,000 tokens. All three inference engines passed comparison with the original model weights.
GPT-6 Luna/high graded extracted final answers using the existing labeled reference and weighted Boolean rubric.

| Difficulty | Mean score / 7 | Full credit | Token caps | Mean output tokens |
|---|---:|---:|---:|---:|
| Easy | 5.151 | 121/192 | 12/192 | 38,414 |
| Medium | 1.917 | 34/192 | 15/192 | 59,628 |

One easy question scored 7 on all 32 answers. Every medium question had positive, varied scores.
After dividing rewards by seven, mean within-question population variance was 0.04225 for easy and 0.02864 for medium.
These use 32-answer evaluation groups. They are not measured eight-answer training variances.

The seeded auction example scored 7: it derived the externality payments and canceled the branch terms correctly.
The seeded medium conditioning proof scored 0: it never supplied the required variance decomposition or child induction.
All 12 seeded examples were reviewed. One additional full-credit sensitivity proof repaired its initial error later in the answer.
The [raw examples, receipts and complete screen](https://huggingface.co/datasets/3N3G/internalization-runs/tree/a4a39fc45566f8411ceb0c4ddb7d483aa0404672/miles/easy-medium-group8-before-v2) are archived.

Limits: one sampling run, six questions per difficulty, and training-eligible questions.
The [fresh judge check](GROUP8_JUDGE_FRESH_CHECK_20261203.md) matched 34/40 assistant-labeled totals, so grading remains imperfect.
Training uses all 20 easy and 216 medium variants. Its overall return has a different question mixture from this balanced screen.
The next stage tests the approved 32 problem draws × 8 answers per optimizer update.
