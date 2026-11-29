# Wider-question optimizer batches

Test a larger optimizer batch at the original1e-6 learning rate. The initial32-question/eight-answer setting improved in all six short trials. A tenfold-rate screen instead degraded both losses sharply. Preserve that failure. Increasing the rate is not the next default.

Run fresh seed1701 GRPO and CISPO trials with64 questions times eight answers, global batch512, versus the completed32-times-eight controls. Request at most30 minutes per loss on one MI350 GPU. Keep model, data, reward, full sampling support, loss settings, normalization, staleness limit, inference mode, per-GPU token cap and learning rate unchanged. Raise only the asynchronous sample-concurrency bound to512 to accommodate the larger batch.

The native dynamic microbatch planner still limits tokens per microbatch to9216. A512-answer optimizer update therefore accumulates more microbatches rather than requiring all answers in GPU memory together. Record actual microbatch counts. Do not call gradient accumulation one. Larger batches are expected to consume more time per update and produce fewer optimizer updates under the same allocation limit. With a fixed learning rate, the total optimization schedule also changes. This is an engineering batch-size comparison, not an isolated causal test of gradient variance.

Compare final-minus-baseline development accuracy and measured allocated-time curves. Report consumed answers, question groups, updates, training reward variance, entropy, reference divergence, gradient norms, weight age, caps and lengths. Use the existing paired question-bootstrap calculation with seed20261129. Single-seed differences remain exploratory, and baseline inference variation still limits small effects. Do not select the best intermediate score as the endpoint. No official test access or paid judges.

The eight-GPU reservation check and original20:22:26 UTC deadline remain binding. Preserve all frozen configurations and artifacts. Replicate only after results justify it and time permits.
