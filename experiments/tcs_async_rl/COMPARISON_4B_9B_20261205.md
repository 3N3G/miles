# Existing 4B development scores and 9B test-screen scores

These scores do not measure which model is stronger. The question sets and judges differ.

| Model | Questions | Answers | Mean fraction of rubric points | Full-credit answers |
|---|---|---:|---:|---:|
| Original Qwen3.5-4B | Six easy and six medium |384|50.48%|155/384 (40.36%)|
| Qwen3.5-4B after 23 RL updates | Same 12 development questions |384|56.03%|155/384 (40.36%)|
| Original Qwen3.5-9B |119 hard and one medium |960|11.05%|1/960 (0.10%)|

The 9B dataset contains 120 FOCS/STOC 2026 questions. Its authors selected questions where that model earned below 40% mean rubric credit. The 4B questions were training-eligible. Their paper IDs do not overlap this 9B set.

The dataset card calls its 0.110 metric `pass@1`. Recomputing all eight scores per question verifies that this is mean normalized rubric credit. It is not the fraction of fully solved answers. Its `best@8` of 0.229 is likewise mean maximum rubric credit. Only one question has any full-credit sample. There are 23 all-zero questions and 69 capped answers out of 960.

For 9B, mean credit is 8.42% on proof writing and 13.68% on proof strategy. Generation used temperature 1, top-p 0.95 and a 90,000-token cap. The card names GPT-5.6 Luna/high as judge. Our 4B screens used top-p 1 and GPT-6 Luna/high with the frozen v5 prompt. Both used temperature 1 and a 90,000-token cap. The 9B judge prompt is not provided in this repository, so identical grading cannot be verified.

No new inference or judging ran. Analysis read only score and provenance columns, without inspecting held-out problem, rubric or reference text. No model-difference confidence interval is meaningful for these unmatched samples. A controlled comparison would evaluate both model sizes on the same questions with the same grading contract.

[Pinned 9B dataset and card](https://huggingface.co/datasets/ian-and-friends/TCSBench_2026_eval/tree/7e457d1f7ecdba6f840e2b7171d15e229410142e). [Verified aggregates and parquet checksum](evidence/4b_9b_existing_score_comparison_20261205.json). [4B methods, uncertainty and raw examples](RESULTS_GROUP8_MATCHED_20261205.md).
