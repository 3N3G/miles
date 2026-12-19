# Qwen3.5-4B stopped before its first resumed update

Could further reinforcement learning improve proof strategy after [15 updates](STRATEGY_COMPARISON_20261219.md)? **The continuation completed zero updates.** The trainer ran out of GPU resources while computing the reference model’s token probabilities. The last usable model remains the one evaluated after 15 updates. There is no new estimate of improvement or a plateau.

The model received a proof question alone. GPT-6 Luna graded final answers against a hidden reference and rubric. We kept the same 174 training questions and excluded the 64 validation papers and all FOCS and STOC 2026 questions.

The attempted batch held eight answers per question. The 120 answers to 15 hard questions averaged 0.85/7. Eight answers to one medium question averaged 5.25/7. Of the 128 answers, 104 came from the previous run’s unused buffer. The 24 new answers averaged 2.08/7, while the combined batch averaged 1.125/7. These means describe different question mixes.

One randomly sampled hard example asked for a lower bound covering “every proper learner” in a classification problem. Qwen identified “statistical indistinguishability” but then discussed an “empirical risk minimizer” as the learner. Luna awarded 1/7 for recognizing the obstacle. A review with the grade hidden gave 0/7 because the answer never showed why every learner must face it. Two of the eight answers earned one point each. The other six scored zero.

[Full prompts, answers and grading decisions](https://console.cloud.google.com/storage/browser/_details/cmu-gpucloud-geney/research-artifacts/miles/strategy-rl-bedrock-v2/results/748b94ae24c63fdee7dfe51bc68748d6652c6415bad5f273b80bba23fc22f321.tar?generation=1797681512188824) are in `hard.json` and `medium.json`. The review sampled from early nonempty answers outside the first completed question. It cannot estimate judge accuracy. The [failure audit](evidence/strategy_resume_terminal_20261219.json) records the batch, memory samples and archive checks.
