# Complete Countdown comparisons with repeated sampled inference

The user explicitly approved replacing the failed near-exact-response prerequisite with repeated sampled rollouts and error bars. This is a new measurement protocol for the eight existing fixed Qwen3.5-4B policies. Preserve every old plan, configuration, failed qualification and result. No new training, model, task generator, prompt or reward. Exact output agreement is a diagnostic, with no pass threshold for stochastic comparisons.

## Question and scope

Do the saved policies improve sampled solvable success over their initial model, under one common runtime? Compare both losses on solvable-only, mixed, mixed-with-give-up and solvable standardization conditions. If gains are uncertain, report their intervals and actual outputs. Do not call a method a population winner from one training seed. The cheapest initial checks are one sampled initial-policy job and one restored-policy job, run concurrently with an independent numerical reference diagnostic.

The November29 experiments used45.1878 physical GPU-hours. This repair permits at most40 further GPU-hours, eight simultaneous physical GPUs and twelve hours from its recorded authorization start. Every regular evaluation requests at most60 minutes on one MI350. Use30 development jobs, at most6 final protected jobs and one reference diagnostic. Reserve three job-hours for demonstrated repairs. No paid judge. Existing submission/monitor/finalization helpers enforce resource limits and immutable inputs.

## Fixed data, models and reward

Use Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a. Restore the exact final parameter checksums of all eight completed training runs. Fresh baselines use the pinned original weights. Tool availability has separate initial baselines for check-only and check-plus-give-up. Keep thinking,16384 output/trajectory tokens,32768 context and40 tool calls. Reward version4 and exact positive-integer/four-distinct-card arithmetic remain unchanged.

Every policy uses the same96 fresh solvable development questions and32 certified impossible questions, taken from the existing mixed development inputs. Example: target7040 with[10,21,32,38,46,68,84,89,91,95], solved by10*32*(68-46). Witnesses and solvability labels are not shown to the model. All146 supplied evaluation pairs remain excluded from training and development. The official GSM8K test remains unread.

## Repeated measurement

Run three fresh engine starts per policy, with two independently seeded primary answers per original question in each start. This gives six primary answers per question,768 per policy and7680 across ten policy/baseline entries. Pair question, primary replica and evaluation-block indices across policies. Seeds are unique across the three primary blocks and match across policies. Shuffle request order with a fixed block-specific seed, identically within each tool condition. Preserve sampling temperature1, top_p1 and full support top_k-1.

In each engine, also repeat the same two control seeds on16 fixed development questions, selected before inference: three per solvable band and four impossible. These32 extra answers measure variation across engine starts at matched seeds. They do not enter primary success estimates or policy selection. Total development inference is8640 answers. Keep control and primary metadata outside model messages.

Use the existing final common numerical profile: deterministic Triton full attention, FP32 inference projection, no radix caching, no graph replay, Torch argmax path and SGLang AITER disabled, with scheduler overlap disabled. These flags reduce known numerical variation. They do not certify exact generation. Record actual engine settings. A small independent Transformers fixed-batch reference diagnostic checks common token prefixes and logits, while sampled comparisons proceed independently. Failure to achieve exact text agreement does not block evaluation.

## Checks and statistics

Require exact source-weight restoration, unchanged formatted prompts and labels within tool condition, distinct primary seeds, complete expected sample IDs, finite outputs, zero optimizer updates, exact reward replay and independent verification of every successful model action. Correct witness, wrong-target, invalid-division and reused-number CPU controls must pass. Capped trajectories remain scored outcomes. Do not silently drop them or replace failed answers.

Primary metric: sampled solve rate on the96 original solvable questions. Report correct impossible give-up, false give-up, shaped return, caps, tokens and tool errors separately. Average two primary samples within engine and three engine blocks within question. Report paired-question bootstrap95% intervals and crossed question/evaluation-block bootstrap95% intervals,10000 resamples, seed20261130. Preserve pairing for initial/trained and loss/condition contrasts. Report each engine block and matched-seed replay disagreements separately. The crossed interval includes observed evaluation-block variability, with only three blocks. Neither interval measures training-seed uncertainty. Never count768 answers as768 independent tasks. No confirmatory significance tests or post-hoc threshold changes.

Select the trained policy with highest development sampled solvable success, breaking exact ties lexicographically by source name. Freeze the full development analysis and selection before model inference on the supplied146-pair union. Then evaluate only that fixed policy and its matched initial baseline, with three fresh starts and two independent primary answers per protected question. This is one predeclared final evaluation stage. Do not tune after viewing protected outcomes. Use paired original-question intervals and report86 solvable and60 impossible questions separately.

## Outputs and supervision

Plot solvable gains with crossed-bootstrap error bars, paired loss/data-condition contrasts, and return/caps/give-up separately. Label one training seed and three evaluation blocks. Read uniformly sampled corrections, regressions and give-up transcripts beside aggregate numbers. Save every raw transcript and exact configuration privately on Hugging Face. Publish a separate W&B evaluation run with explicit evaluation coordinates. No fake optimizer steps. Keep foreground supervision through terminal scheduler state, source/checksum/reward verification, full upload readback and final report.

## Results

Pending actual inference. Prepared inputs do not count as completed comparisons.
