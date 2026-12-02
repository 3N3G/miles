# Cap continuation: final fixed screen

The [approved plan](CAP_PENALTY_RUN_PLAN_20261130.md) owns the scientific protocol and compute limits.
This is preparation. The current training job remains active. No screening job has been submitted.

## Derive the fresh configuration after the final save

1. Verify the terminal training state and actual final checkpoint iteration N. Preserve all used configs.
2. Copy `checkpoint_screen_final236_v1.json` into a new cap-screen config. Never edit that completed screen's config.
3. Set `evaluation_only=true` and keep `scope.optimizer_updates=0` as an integer.
   The zero-update storage preflight reserves conversion/workspace space without a training checkpoint copy.
4. Change only the new run/job names and run-specific paths, the source checkpoint root/iteration, and the source publication file.
   Keep the pinned12-question bundle,32 answers per question, seed20261124, thinking, sampling, context and v5 Luna/high judge.
5. Use the actual N and the cap run's `events/main.jsonl` for the source identity check.
   All three engines must match the final source in both initial broadcasts.

The approved final screen adds at most two hours on eight AMD GPUs.
The baseline is `checkpoint-final236-screen-v5` at checkpoint136, not the earlier checkpoint108 comparison.
The12 tasks cover six easy and six medium questions from12 distinct papers.
Training's236 task variants represent178 underlying nodes across146 papers. Data remains unchanged.

## Transfer service ownership and spending

- Finish training finalization first. Close/drain its owned reward service and tunnel before reusing port18500.
- Transfer the exact settled append-only judge ledger and verify its SHA256. Keep the cumulative25USD cap.
- Freeze and push the fresh config/code, pull on AMD, and submit from a fresh checkout.
- Reuse the existing checkpoint-screen entrypoint and scorer/tunnel ownership pattern.
  Do not blindly call `supervise.py`: it expects a training `resource_stop` policy that this evaluation config lacks.
- Keep foreground supervision through terminal state, zero-update checks, full sample counts, archives and W&B verification.

## Validate and compare

Run `screen_results` only with the complete384-answer trace, original judge receipts, and matching source-weight proof.
If the VM trace was evicted after immutable verification, reacquire its AMD copy and verify the archived size/SHA256 first.
No inference/provider failure may become a zero score.

Use the existing comparison command with the explicitly approved uncertainty parameters:

```bash
python -m experiments.tcs_async_rl.compare_screens \
  --before <checkpoint136-screen-directory> \
  --after <new-cap-screen-directory> \
  --output <new-comparison-directory> \
  --bootstrap-seed 20261130 --bootstrap-resamples 10000
```

This checks identical questions, grader and sampling fingerprints.
It reports paired question-bootstrap intervals separately for each difficulty, using six question means per stratum.
Full-credit and cap counts convert to fractions before resampling. Raw rubric scores stay on0–7.
Intervals describe question resampling, with one evaluation run per checkpoint and one training seed.
They do not establish held-out generalization or a causal cap-penalty effect.
The optional flags leave historical comparison generation unchanged.

Attach the final screen/comparison files to the finished training W&B run using the previous screen-attachment pattern.
Verify file checksums, unchanged optimizer history/configuration, and unchanged terminal run state afterward.
Do not append screening answers as optimizer steps. Archive the attachment receipt and all final results.
