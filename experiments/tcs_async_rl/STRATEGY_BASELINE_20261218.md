# How much proof strategy does the original Qwen3.5-4B get right?

The original model averaged **0.227 out of 7** on 64 hard validation questions from separate papers. The descriptive 95% interval was 0.141 to 0.320 across resampled papers. Only 3 of 512 answers earned credit for the central argument selected before generation.

The model saw each question without its reference or rubric. It sampled eight answers per question with thinking enabled and a 90,000-token limit. GPT-6 Luna graded each final answer against the labeled reference and rubric. It matched 34 of 40 assistant scores in an [earlier check](evidence/strategy_bedrock_checks_20261217.json). Accuracy on these hard questions remains uncertain.

| Hard strategy questions | Answers | Mean out of 7 | Zero | At least 5 | Hit token limit |
|---|---:|---:|---:|---:|---:|
| 64 papers outside training | 512 | 0.227 | 420 | 0 | 15 |
| 16 questions eligible for training | 128 | 0.727 | 66 | 1 | 7 |

Even excluding capped responses, the validation mean was 0.221. All eight answers scored zero on 36 of 64 questions.

**Example with central credit, excerpts.** One question asked for a tester on “an arbitrary real-valued function” using a routine for bounded values. The model proposed “we define $h(x) = f(x) - f(0)$”. Subtracting a constant leaves the range unchanged. The answer earned **1/7** for correctly bounding the distance if the routine succeeds. The proposed tester could still fail on a single large outlier.

Both groups are development data. The training pool partly favors questions that previously earned partial credit. Its higher starting score predates training. The [planned comparison](PLAN_STRATEGY_EFFICIENCY_20261213.md) measures change on the same validation papers after training. The benchmark stayed untouched.

[Score distributions and proof checks](evidence/strategy_before_20261218.json) · [Private archive of full examples and decisions](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-before-bedrock-v1/results/dcf729d0ee05b1fda67b8a2757d2e497af55e3f7d3d0c46e257b309505056aeb.tar?generation=1797581322231931) · [Individual archive receipts](evidence/strategy_before_receipts_20261218.jsonl)
