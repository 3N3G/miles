> Superseded by the user-selected [fixed-eight plan](PLAN_MEDIUM_HARD_GROUP8_20261205.md). No extra attempts are selected. This file preserves the earlier unused proposal.

# Experiment: medium/hard TCS reinforcement learning with bounded extra attempts

## TLDR

The user requested a new medium/hard RL run and explicitly withdrew the easy-inclusive rerun. The eligible pinned corpus contains216medium and2283hard questions,2499total. Entire FOCS/STOC2026cohorts remain excluded. The user clarified that avoiding all-zero groups can mean sampling additional answers on that same problem. The adaptive sampling rule is awaiting their selection. No new GPU job is submitted.

## Background / motivation

The previous23-update easy/medium run increased held-out rubric credit4.52%to5.33%, with0/960full-credit answers in either condition. Most added credit was proof writing. The completed test is not a new tuning source. The [held-out report](RESULTS_HELDOUT_4B_20261205.md) documents judge errors and uncertainty. The user's new question is whether medium/hard training can learn from useful contrasts without consuming batches on uniformly zero quality grades.

## Concrete question we are answering

Can bounded extra attempts rescue initially all-zero medium/hard problems and support learning within the same training-time limit? A rescue means that later answers obtain nonzero original rubric credit, creating quality-score variation with the retained initial zeros. A higher filtered training return alone would not establish model improvement because adaptive selection changes the training distribution. No improvement would rule out this implementation and budget, not all hard-task RL.

## Methodology

- Model: preserve the previous original Qwen3.5-4B start, revision851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a. Do not silently resume checkpoint22.
- Data: `ian-and-friends/tcs_v3@8e486f2d980d926fa5543efe7f1f2adf475ce3ea`, the ten existing eligible2023–2025FOCS/STOC and2023–2026SODAshards. Select all216medium and2283hard labels. Exclude all easy rows and entire FOCS/STOC2026cohorts. CPU preparation must freeze the identity manifest, exact input hashes and one complete formatted example per difficulty before submission. Keep supplementary no-overlap checks against existing held-out metadata. Do not read additional sealed question content.
- Sampling proposal pending user selection: start with8answers. If every raw rubric score is0, add8more. If all16remain0, add16more. Stop by32answers. Retain all previous attempts when training a rescued group. Preserve source-weight versions, sample identities, grade receipts and original scores. Do not extract a successful answer into a manufactured group or retry indefinitely. The precise handling of still-zero and other constant-score groups must be frozen before implementation or submission.
- Unselected alternatives: fixed8and move to a fresh prompt, or fixed16for every prompt. No arbitrary two-thirds medium mixture or unapproved per-question cooldown has been chosen. All2499problems are eligible. A dynamic training selection will differ from uniform exposure.
- Compute proposal: preserve one12-hour training allocation on8qualified AMDMI350GPUs. Keep the previous one-hour saving margin and deterministic resource guards. Any additional diagnostic or before/after screen allocations need to be listed in the finalized plan. Queue comparison and owning-thread hooks remain required. No duplicate allocations.
- Optimization: preserve async CISPO, learning rate1e-6, batch256answers, full-support sampling at temperature1/top-p1/top-k−1, thinking and90koutput/98304context. Preserve the quality normalization,0.05centered cap advantage, optimizer and model topology. Adaptive group sizes mean that the number of problems per update is no longer fixed at32. Define group-aware batch packing before running. Do not cut or mix groups merely to fit256answers.
- Judge: unchanged accepted labeled-reference v5, GPT-6Luna/high and original0–7weighted rubric. Infrastructure failures remain errors, not zero grades. The previous score-visible audit found false-positive and conditional-credit inconsistencies. Validate real grades on training-only examples before interpreting rescue events. No prompt tuning against completed held-out test outcomes.
- Controls: original/HF source equality, three-engine publications, group membership and token-weight provenance. Extra attempts must be distinguished from new independent prompts. Check whether sampling spans weight publications and preserve all such metadata. Validate a must-work synthetic scored group and a must-not-work uniform-zero group in CPU tests without inventing model performance.
- Seeds: preserve20261124for model sampling. One training seed. Adaptive stopping changes draw consumption, so equal seeds do not imply paired generated texts.
- Metrics: raw reward before and after selection, retained-group reward, full-credit rate, score variance, zero-group rate, rescue fraction separately at8→16and16→32, extra generated tokens and judge cost per rescued group, groups and distinct problems per update, exposure by difficulty/category, all discarded outcomes, entropy, reference divergence, trainer/rollout mismatch, effective sample size, clipping, gradient norms, actual accumulation and staleness. Compare useful groups per GPU-hour, not only reward per optimizer update.
- Evaluation and statistical test: pending final plan. Keep evaluation draws fixed and nonadaptive. An adaptive rescue fraction is a sampling-efficiency metric, not a fixed-budget solve rate. A clean strategy-versus-writing comparison needs adequate paper/question coverage in each category. The previous12-question development screen has only5strategy questions. Do not silently reuse the completed held-out test repeatedly for tuning or claim an unfiltered matched causal comparison from changed data and sampling.
- Planned plots: rescue rate versus total attempts8/16/32, generated tokens per rescued group, raw and selected reward separately, strategy/writing validation scores with uncertainty, normalized within-group variance, entropy/divergence, lengths/caps and realized group sizes per update. Include raw rescued and still-zero transcripts selected without outcome cherry-picking.

## Results

No generation, new judging, optimization or GPU submission has run. Code inspection confirms the default async buffer supports reward filtering, but its drain explicitly asserts a fixed number of samples per group. Variable8/16/32groups need implementation and validation. Reward normalization uses explicit group identities, and the existing cap hook reuses that owner. Do not claim a command-line flag already implements this proposal.

## Global takeaways

Pending measurements and researcher interpretation. Extra draws increase discovery probability and cost. They do not increase an independent answer's success probability, and outcome-dependent stopping changes sampling. Retaining unsuccessful attempts avoids discarding their evidence, but does not prove that a standard GRPO estimator is unbiased under adaptive stopping.

## Next steps

1. User chooses the bounded retry/group rule.
2. Freeze treatment of unsuccessful groups, group packing, evaluation and allocations. Prepare and review exact inputs.
3. Implement and validate under the approved design, then submit once and supervise through saving, immutable archives and W&B closure.

## Questions

The owning-thread selection question asks whether to use adaptive8→16→32, fixed8or fixed16. The previous easy/medium75%static-cutoff question is superseded by the user’s medium/hard request. The new design is not launched while the group rule remains unselected.


## Literature audit before protocol selection

The [source-backed research audit](evidence/medium_hard_policy_gradient_research_20261205.json) distinguishes sparse full-proof success from useful partial-credit variation. In the existing original-model screen,223of952answers on119hard questions earned nonzero credit, and54of119groups had varying quality scores. No answer earned full credit. These are held-out results, not a screen of the new2283hard training problems. They do not authorize test-based prompt or parameter tuning.

Rubric-reward and adaptive-allocation papers support investigating this regime, but do not validate the particular8→16→32heuristic or our judge. Published allocation methods optimize a fixed budget using estimates of informativeness rather than automatically spending most on every zero group. The simple proposed rule remains a researcher-selected variant, not an established optimum. Retaining failed attempts does not remove outcome-dependent stopping bias. Measure token and GPU-hour costs, not only generated answer counts. No sampling or optimizer setting changed during the review.
