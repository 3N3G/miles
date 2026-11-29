# Longer GSM8K training: first seed

Historical native-inference results. The [completed common-reference comparison](RESULTS_TOY_GSM_COMMON_REFERENCE_20261129.md) gives the final six-policy comparison.

Both saved endpoints improved over their initial policies. The curves remain noisy. This first seed does not establish a reliable upward trajectory or a winning loss.

Two fresh Qwen2.5-0.5B-Instruct policies trained on7217 GSM8K questions. Each update used32 questions and8 answers per question. Both used asynchronous generation, learning rate1e-6 and exact boxed-answer grading. One used the clipped policy loss with Group Relative Policy Optimization (GRPO). The other used Clipped Importance Sampling Policy Optimization (CISPO). Each used one MI350 GPU for about116 minutes, including initialization, evaluations and saving. Development accuracy used the same256 questions throughout. The official test remained unread.

|Loss|Initial|Saved endpoint|Updates|Change, percentage points|95% paired interval|
|---|---:|---:|---:|---:|---:|
|GRPO|166/256|178/256|719|+4.69|−1.17 to+10.94|
|CISPO|170/256|194/256|674|+9.38|+3.91 to+15.23|

Intervals resample development questions, not training seeds. Greedy inference varied despite matching initial weights. At about30 and60 allocated minutes, both losses scored70.3% and71.9%, respectively. Their later endpoints diverged. Lines connect measured evaluations without extrapolation.

Raw corrections include formatting and reasoning. GRPO changed an unboxed, already-correct pants price6 into boxed6. CISPO changed invented concert attendance300 into the correct1500, solving16a=6000. A regression double-counted a return journey, changing40 miles to50. Another mixed dollars and cents, then repeated text to its token cap.

Every update's varied-group fraction matched its independent reward summary. Sampled first/final batches contained32 correct question groups of8 answers, with finite, aligned generation log probabilities. Training rewards rose while entropy fell. These checks support functioning optimization, but do not remove inference variation or development-set reuse. All three seeds per loss have now finished. Their common-reference comparison is linked above.

[Time curves and metrics](https://huggingface.co/datasets/3N3G/internalization-runs/tree/9155be09f862827285118e1353723b1c2799f148/miles/toy-gsm-long-seed1-analysis-v2) · [Raw examples and process audit](https://huggingface.co/datasets/3N3G/internalization-runs/tree/f00a17b62dea9e4bc07e2af0c924743ef921d149/miles/toy-gsm-long-audit-v1) · [Exact plan](PLAN_TOY_GSM_LONG_20261129.md)
