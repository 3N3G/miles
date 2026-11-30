# Countdown comparison methods and checks

## Fixed policies and training

Qwen/Qwen3.5-4B was pinned to revision 851bf 6e 806efd 8d 0a 36b 00ddf 55e 13ccb 7b 8cd 0a.
We measured the final saved parameters of eight completed runs.
All eight parameter maps differed from their common initialization.
The selected solvable-only GRPO checkpoint had 25 optimizer updates.

GRPO here means clipped PPO with group-centered advantages.
The two marked standardization arms additionally divide by the group standard deviation.
Both losses used fully asynchronous training.
Each update used eight prompts and eight answers per prompt, giving 64 answers.
Actor and rollout workers shared one physical MI 350-class GPU through offload/retract.
Dynamic microbatches used a maximum of 18,432 tokens per GPU.
The number of gradient accumulation microbatches varied with sequence lengths.

Training used constant learning rate 1e-6, Adam betas 0.9/0.98 and weight decay 0.1.
Entropy and KL loss coefficients were zero.
GRPO clipping parameters were 0.2/0.28. CISPO used 10/4.
The maximum weight staleness was two.
All runs used training seed 1701.
The policies completed 18–25 updates in 106–113 allocated GPU-minutes, including startup, evaluation and saving.
Exact original configurations are attached to both W&B evaluation runs and their HF archives.

## Data and environment

The fresh training sets contained 2,400 solvable questions or 3,200 questions with 25% impossible cases.
The model must select exactly four distinct cards from ten numbers.
Allowed operations are addition, subtraction, multiplication and division.
Every intermediate result must be a positive integer.
The model must submit the expression through the check tool.
The give-up condition adds a real give_up tool.

Development used the same 96 solvable questions and 32 certified impossible questions for every policy.
The supplied evaluation-file union contained 146 distinct protected pairs:86 solvable and 60 impossible.
All protected pairs were excluded from training and development.
Solvability witnesses, subset counts and difficulty labels were absent from model messages.
Reward version 4 remained unchanged. No LLM judge or paid API was used.

## Sampled inference

Every fixed policy received three fresh engine starts.
Each start generated two primary answers per original question.
Temperature was 1, top_p 1 and top_k−1.
Thinking was enabled, with 16,384 trajectory tokens,32,768 context tokens and 40 tool calls.
The trajectory limit includes tool observations.

Every job used the same deterministic Triton full/linear attention profile and FP 32 inference projection.
Radix caching, graph replay, scheduler overlap and SGLang AITER were disabled.
The engine used Torch sampling, maximum 64 running requests and static memory fraction 0.65.
Actual reports for all 36 evaluation engines matched the frozen settings.
The runtime did not require exact generated text agreement.

Development primary seeds used base 20261130. Protected primary seeds used base 30261130.
Block and per-question offsets keep every primary trajectory's turn seeds distinct.
The protected ranges were fixed before protected inference.
All policies share the corresponding seeds within a cohort.

Each engine also generated 32 matched-seed control answers on 16 fixed development questions.
These controls are excluded from primary estimates and policy selection.
No control trajectory changed solved status across the three starts of its fixed-policy/cohort group.
Some texts and shaped rewards changed.
These are limited control observations, not a certification of universal deterministic generation.

The independent Transformers diagnostic used eight case labels and seven unique common token prefixes.
All repeated SGLang next-token choices matched within each prefix across request batch sizes 1 and 8.
Two unique prefixes differed from the Transformers top choice, with top-logit gaps 0.00918 and 0.02678 nats.
The 144 token comparisons are correlated diagnostic observations, not an accuracy sample.
This does not isolate the cause of the earlier failures.

## Selection and statistics

The primary metric is sampled solve rate on solvable questions.
Average the two answers within a question/start, then the three starts.
Both reported intervals preserve original-question pairing.
The primary displayed 95% interval resamples questions and paired evaluation blocks.
The alternate interval resamples questions conditional on the observed blocks.
Both use 10,000 resamples and seed 20261130.

Development selected the trained policy with the highest absolute solvable rate.
Exact ties use lexicographic source names.
The complete development analysis and selection were frozen before protected inference.
Only the selected fixed policy and its matched initial baseline received protected inference.
No policy, prompt, reward or inference protocol was tuned after protected outputs.

We report eight trained-minus-initial contrasts and ten planned condition/loss contrasts.
These are exploratory measurements with one training seed.
No confirmatory significance or method-wide superiority claim is made.
W&B's evaluation/block coordinate represents repeated measurements, not optimizer progress.

## Verification and raw review

All 10,584 trajectories passed complete sample-ID coverage and exact reward replay.
Every successful model action passed an independent four-card, positive-integer arithmetic checker.
All evaluations performed zero new optimizer updates.
Each engine's parameter hash map matched its intended initial or saved source.
All source configurations and failed qualification attempts remain preserved.

We read one full formatted successful input/output for each of ten development entries and both protected entries.
Those examples were uniformly sampled conditional on success.
We also reviewed complete environment action/feedback transcripts for 35 development and four protected change examples.
Reasoning excerpts were checked for those change examples.
This does not claim a full manual read of every reasoning token.
The stored raw examples include full reasoning, prompts, actions, feedback and rewards.

One development regression emitted 13 turns without closing its thinking segment.
The parser rejected those turns under the frozen interface contract.
Its remaining parsed check used an unavailable card.
We preserved this measured failure and made no post-selection protocol change.

## Resources and evidence

The new measurement included 36 successful sampled-evaluation jobs, one successful reference diagnostic and 14 failed/retired reservations.
All 51 reservations have verified immutable HF readbacks.
They used 28.944444 GPU-hours, with peak simultaneous physical GPU count 7.
The two calendar authorizations shared one 40 GPU-hour pool.
Earlier exploration used 45.187778 GPU-hours.
Combined accounting covers 162 terminal jobs and 74.132222 GPU-hours.

The W&B development and protected publications verified 563 and 91 scalar values, respectively.
They also verified all 17 expected files and both exact analysis hashes.
A missing configuration hash during initial metadata propagation now triggers readback retries.
The publisher still rejects a mismatched analysis hash and duplicated evaluation coordinates.
The relevant CPU suite passed 20 tests. The final index verified all 51 job archives.

[Development analysis](https://huggingface.co/datasets/3N 3G/internalization-runs/blob/cb 8af 26a 231e 6a 615895847db 9549e 795ce 9c 4ba/miles/countdown-sampled-development-20261130-v 1/analysis.json), [protected analysis](https://huggingface.co/datasets/3N 3G/internalization-runs/blob/b 4b 898af 0e 952980c 08333214f 835017020bdfac/miles/countdown-sampled-protected-20261130-v 1/analysis.json), and [complete job archive index](https://huggingface.co/datasets/3N 3G/internalization-runs/blob/c 1b 3b 1ca 38ec 7191d 5471809f 0ec 6cd 846d 378c 5/miles/countdown-sampled-result-index-20261130-v 1/result-index.json) own the full measurements and provenance.
Checkpoints remain on AMD and were excluded from result uploads.
