# Matched rubric-score distributions

Gray bars show the original Qwen3.5-4B model. Blue bars show checkpoint 22 after 23 optimizer updates. Each difficulty contains 192 answers per checkpoint: six fixed training-eligible questions, with 32 sampled answers each. Both screens use the same sampler and Luna/high judge. No new inference or grading was performed.

![Before/after score counts](rubric-score-distributions.png)

[Exact counts and percentages](score-counts.csv). [Input fingerprints and histogram validation](distribution-provenance.json). [All source answers and actual judge receipts](https://huggingface.co/datasets/3N3G/internalization-runs/tree/8ff74adff1bbf6858f3d8094a4f342ae887bb19e/miles/group8-matched-comparison-20261205/DETAILS.md).

These are observed counts. No inferential error bars are shown. One training seed was run.
