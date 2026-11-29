# Countdown training completed, but its inference comparison did not qualify

Eight runs completed 18–25 finite optimizer updates with inspected checkpoints. In total, they trained on 10,944 answers. Inference failed the repeatability criterion, so no common learning comparison qualified. The supplied evaluation files received no model inference.

Each fresh Qwen3.5-4B policy used one MI350 GPU. Updates contained eight question draws and eight answers per draw, with learning rate 1e-6. Answers allowed 16,384 tokens and 40 tool calls. Exact arithmetic required four distinct available numbers and positive integer intermediates.

Fresh training data contained 2,400 solvable questions or a mixture with 800 certified impossible questions. Both losses tested solvable-only, mixed, and mixed-with-give-up conditions. Two additional solvable-only runs enabled group standard-deviation normalization. All 146 supplied evaluation pairs were excluded from training.

Native greedy curves moved in both directions. Equal initial weights already produced 25/96 changed correctness verdicts in one paired control. We tested four numerical repairs on the same 96 fresh questions, requiring at least 95% full-token equality and zero changed solve verdicts.

| Cumulative inference setup | Exact token sequences | Changed solve verdicts |
|---|---:|---:|
| Deterministic Triton, FP32 projection, cache off |90/96|1|
| Also graphs off and Torch argmax |91/96|2|
| Also SGLang AITER flag off |90/96|0|
| Also scheduler overlap off |92/96|1|

All model weights and initial inputs matched within each pair. None passed both criteria. The remaining numerical cause is unresolved.

The final changed question had target 4295. One engine repeated calculations until its cap. The other checked `94*46-(93-64)=4295` and succeeded. Both rewards passed independent verification. This was the complete changed-verdict set for that pair.

All source traces, optimizer coordinates, final saved boundaries, W&B scalars and successful arithmetic checks were verified. [The training audit](RESULTS_TOY_COUNTDOWN_TRAINING_AUDIT_20261129.md) records actual question exposure and rare give-up behavior. These results verify functioning rewards and updates. They leave the relative learning value of the Countdown setups unresolved.

A separate checkpoint test restored every parameter exactly and performed zero new updates. Under the original native inference setup, 17/64 solve verdicts changed. The same saved policy scored 19/64 before reloading and 22/64 afterward. [The integrity evidence](evidence/toy_countdown_checkpoint_reload_20261129.json) separates successful weight restoration from failed output replay.

[Full failure transcripts and proofs](https://huggingface.co/datasets/3N3G/internalization-runs/tree/b2f4d53614f1f42feb61330498009c2417d54adf/miles/toy-cd-qualification-failure-audit-v1) · [All eight native curves and health metrics](https://huggingface.co/datasets/3N3G/internalization-runs/tree/e0609b4dbc2ef4e6f279e3d8ee67502c6434bfb6/miles/toy-cd-eight-source-native-analysis-v1) · [Source audit](evidence/toy_countdown_final_audit_20261129.json)
