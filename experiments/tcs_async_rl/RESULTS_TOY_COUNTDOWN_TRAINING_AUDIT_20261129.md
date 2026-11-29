# What the Countdown policies actually trained on

The six main runs used 144–200 distinct training questions each. We verified all 127 accepted optimizer batches: 8,128 answers and 1,016 prompt draws across runs. No question repeated within a run. Preparing thousands of questions did not mean the model trained on all of them.

Each fresh Qwen3.5-4B policy used eight prompt draws and eight answers per draw, learning rate 1e-6 and one MI350 GPU. Runs completed 18–25 updates in about 106–113 minutes, including evaluation and saving. Conditions compared solvable-only data, 25% certified impossible data, and the same mixture with a give-up tool. Each condition used GRPO or CISPO. The supplied evaluation files were excluded from training.

Solvable-only runs used 200/2,400 questions. Mixed runs used 144–160/3,200. Both mixed conditions without give-up accepted exactly 40 impossible questions among 160 draws. Aggregate difficulty counts remained near the prepared mixture. Early and late batches had different difficulty mixes. This limits conclusions from rising training reward alone.

| Accepted training outcome | GRPO | CISPO |
|---|---:|---:|
| Correct give-up on impossible questions |1/288|0/304|
| False give-up on solvable questions |2/864|3/912|

We replayed every give-up tool sequence and reward. All six followed failed checks. On certified impossible target 3944, four failed checks preceded a give-up. Its return was 0.21 after five calls and three invalid checks. A false give-up on solvable target 1314 earned −1.05.

Positive abstention examples were rare. This audit does not isolate a prompt, reward or optimization cause. It also does not establish development improvement. Original greedy evaluations failed numerical repeatability checks. Fixed-question common-reference measurements are a separate test.

[Every accepted question draw](https://huggingface.co/datasets/3N3G/internalization-runs/tree/52af87e3d3e827a78e5758efe6705854e08203bd/miles/toy-cd-training-exposure-audit-v1) · [All six give-up transcripts](https://huggingface.co/datasets/3N3G/internalization-runs/tree/481fbe583a27f28c629ca8da1f33465bbfd4b358/miles/toy-cd-giveup-transcript-audit-v1) · [Review](evidence/toy_countdown_giveup_transcripts_20261129.json)
