# Math-control implementation and reward audit

We audited both 250-update Qwen2.5-0.5B runs on GSM8K. The [results report](RESULTS_GSM8K_CONTROL_20261128.md) gives the setup and uncertain accuracy gains. This audit found no mismatch in the checked optimizer, replay, checkpoint metadata or logging paths.

## Completed asynchronous-run checks

| Check | Observed result |
|---|---|
| Optimizer history | 250 contiguous updates, all recorded scalars finite |
| Weight publication | 251 publications, including initialization; all six engines agreed |
| Initial weights | All 170 native parameter checksums matched the reference initialization |
| Consumed data | 32,000 answers, 1,000 distinct training questions, zero validation overlap |
| Reward variation | 805/1,000 groups varied; 150 were all correct and 45 all wrong |
| Probability replay | First and final batches: 52,246 token positions passed support-alignment checks |
| W&B | All 20,194 training scalars and 56 evaluation scalars matched native records |
| Checkpoint | Iteration 249 matched 250 updates; four files inspected, reload untested |

All three local optimizer-direction checks were positive. Gradient norms ranged from zero to 3.584 before clipping. The single zero-gradient update had four all-correct groups, hence zero advantages. Adam still changed its weights.

Full-policy entropy changed from 0.1805 to 0.1298. The reference-policy divergence proxy reached 0.0746, ending at 0.0649. The trainer/rollout divergence proxy stayed between 0.000172 and 0.000670. Sample staleness reached four versions, below the limit of six. Dynamic gradient accumulation used two to four microbatches per GPU per update.

## Limits relevant to the noisy curve

- The asynchronous run used four questions per update. The reference used 32 and filtered constant-reward groups. Their 32,000 versus 64,000 consumed answers also represent different exposure.
- Sampling differed. In the first asynchronous batch, 22,314/28,419 token positions allowed one token. Their normalized log probability was zero. These positions provide no gradient through a fixed one-token support. We checked the first and final batches, rather than reconstructing every GPU logit.
- Fresh-weight baseline scores disagreed on 16/256 questions despite matching parameter checksums. The cause is unresolved. Runtime decoding was not made fully deterministic. Each arm retained its own initial evaluation.
- Validation fluctuated. The asynchronous final score was 177/256, below its intermediate 193/256. Mean response length fell from 283 to 209 tokens. Posthoc, both-stage boxed answers improved from 168 to 174 correct across 251 questions. Formatting accounts for the other three net gains.

## Reward inspection

Independent arithmetic agreed with 3,558 parsed numeric values across 14 asynchronous validation checkpoints. There were zero disagreements. Seventeen missing-box zeros followed the fixed contract. An unblinded assistant review supported nine remaining symbolic/nonscalar zeros. Partial symbolic reasoning did not receive numeric-answer credit. These checks do not independently validate box extraction or every benchmark label.

A seeded training example exposed a wording ambiguity. Payment per clover gives 200 cents. Counting component leaves/petals gives the stored target, 554. Its group received 31 zeros and one positive reward. This single conditional example does not estimate corpus-wide ambiguity. We preserved its wording, labels and grades.

The [immutable asynchronous archive](https://huggingface.co/datasets/3N3G/internalization-runs/tree/732c50d692072a76c62a2870b087ebab64e44aa3/miles/gsm8k-cispo-v2) contains the full audits and raw examples. [Verified measurements](evidence/gsm8k_cispo_final_20261128.json) link each record by hash. No further GPU job was submitted. A matched-setting comparison or training-seed replication would require a new research decision.
