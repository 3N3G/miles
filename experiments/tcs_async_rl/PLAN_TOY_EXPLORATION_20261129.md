# Twelve-hour exploration of exact-reward toy reinforcement learning

## TLDR

Compare clipped importance sampling policy optimization (CISPO) with group relative policy optimization (GRPO) on GSM8K and Countdown. Run within the authorization's wall-clock and GPU limits. This is exploratory diagnosis, not a confirmatory benchmark claim.

## Background and question

The previous GSM8K comparison changed loss, question count, group size, filtering and sampling together. Its accuracy changes had intervals containing zero. This exploration first matches these settings. It then tests whether Countdown offers a clearer learning signal, and whether an abstention tool helps with impossible tasks.

If accuracy improves across training seeds, preserve the reproducible setting and inspect changed answers. If it does not, use reward variation, entropy, policy divergence and update-direction measurements to locate the failure. Do not call a rising training reward generalization.

## Methodology

The initial model is the pinned Qwen2.5-0.5B-Instruct in `toy_exploration_20261129.authorization.json`. Each training arm starts from those original weights. Use one MI350 GPU with actor and rollout sharing memory, fully asynchronous scheduling, and retract pauses. Qualify this layout before comparisons. Resource repairs may use another recorded layout within the eight-GPU cap.

GSM8K uses the existing pinned 7,217 training and 256 development questions. The official test remains unread. Example: a question asks how many clips Natalia sells in May and June. The model must put the numerical answer in a box. The native mathematical checker gives reward zero or one.

Countdown uses fresh draws from the vendored exact generator. Training seeds are 100 and 104. Development seeds are 101 and 105. Exclude every canonical numbers/target pair from all five supplied evaluation files, and deduplicate across fresh splits. The protected union contains 146 pairs. Those supplied files are used once, after selecting settings on fresh development data. Example format: target 2214, numbers 5,23,34,53,54,59,67,74,90,94. A valid expression is `54 * (5 + (59 - 23))`. This supplied example illustrates the rules and is excluded from training.

Prepare 2,400 solvable training questions, 600 per solution-count band, and 800 impossible questions. Prepare 384 solvable development questions, 96 per band, plus 128 impossible. Generate 45,000 four-digit and 5,000 five-digit training candidates, plus 10,000 independent development candidates. Increase fresh draws only if quotas require it. Match impossible targets to hard solvable targets by digit count, first digit, primality and divisor bucket. Record any infeasible matching rather than silently relaxing it.

Countdown conditions are solvable/check-only, mixed 25% impossible/check-only, and the same mixed rows/check-plus-give-up. Keep the 40-call limit. Exact checks enforce four distinct available numbers and positive integer intermediates. Correct solutions earn +1. Correct give-up on an impossible task earns +0.25. False give-up earns -1. Exhausted budget earns -0.25. Charge 0.002 per call, 0.01 per invalid check, and 0.1 when a token or context cap ends the trajectory. The model sees neither solvability nor witnesses. Report solve rate and abstention separately from shaped return.

Before any Countdown training, the exact random baseline exposed an abstention loophole in reward version1. Always giving up earned -0.127, versus -0.325 for random40-call search. Version2 changes only false give-up from -0.25 to -1, making unconditional abstention worth -0.6895. Preserve the original plan in `PLAN_TOY_EXPLORATION_20261129.before_reward_v2.md`, the used v1 configuration, and its archived baseline. Cancel its still-pending qualification and submit a fresh v2 qualification. The user delegated this reward setup.

Version3 also charges 0.1 for a token/context cap. Without this, a zero-call cap earned -0.25, beating40 valid failed checks at -0.33. It now earns -0.35. Archive the v2 plan in `PLAN_TOY_EXPLORATION_20261129.before_reward_v3.md`. The pending v2 job remains a software qualification only. Main comparisons start fresh under v3 and use a common statement about potential impossibility across all conditions.

Start both losses with 32 questions times eight answers, batch 256, full sampling support, temperature 1, learning rate 1e-6, zero KL penalty, and zero entropy bonus. Both use saved rollout log probabilities. GRPO uses the clipped PPO loss with clips 0.2/0.28. CISPO uses clips 10/4. Record further changes before running and change one setting at a time. Training seeds are 1701,1702,1703. First qualify four updates, then screen matched arms for bounded 30-minute allocations. Replicate promising settings with remaining time. Reserve finalization time and stop new submissions before the absolute deadline.

Primary measures are final-minus-initial development accuracy per seed, equal-allocation-time curves, and Countdown solvable solve rate. Also retain per-band accuracy, correct and false abstention, caps, token counts, tool errors, varied groups, entropy, reference divergence, policy mismatch, weight age, gradient norms and actual microbatch counts. Use random raw transcripts beside aggregate results.

Controls include boxed correct/wrong GSM8K answers, exact Countdown witnesses, invalid division, reused numbers, wrong targets and known-impossible certificates. Require correct loss masks for tool observations, exact token/log-probability alignment, finite gradients and verified weight publication. Evaluate random valid Countdown expressions and always-give-up as cheap baselines.

Report paired problem-bootstrap 95% intervals with seed 20261129. With three seeds, also report each seed and a seed-bootstrap interval. Any significance tests are exploratory, with Holm correction across the executed planned loss/data comparisons. Repeated development measurements select settings and are not held-out test evidence.

## Results

Completed within the original authorization. The [standalone overview](RESULTS_TOY_EXPLORATION_20261129.md) links the actual runs, full results and limits. GSM8K optimization controls improved, with no established loss/reducer winner across three training seeds. Eight fresh-data Qwen3.5-4B Countdown runs completed, but their common numerical measurement failed qualification. The protected Countdown sets and official GSM test received no model inference. Actual allocation totaled 45.19 physical GPU-hours with peak 7 GPUs. Later model, reward, precision and runtime repairs have separate frozen plans/configurations. Unsubmitted conditional Countdown sampled/protected checks remained blocked by their failed gate. The exact original plan bytes are preserved in PLAN_TOY_EXPLORATION_20261129.before_final_results.md.

Plots: development accuracy versus allocated GPU time, one claim per panel; Countdown solve and abstention rates in separate panels; entropy and divergence versus optimizer updates; reward variation, token use and update-direction diagnostics. Show intervals where supported and label single-seed curves.

## Next steps

1. Validate exact rewards, data separation and one-GPU runtime.
2. Run matched losses and Countdown conditions under the bounded authorization.
3. Inspect raw outputs, replicate, finalize checkpoints, verify W&B and archive results.

## Limits and decisions

The twelve hours include preparation and queueing. Existing jobs from other projects remain untouched. No paid judge is used. A successful small-model toy result does not validate the larger TCS experiment. Interpretation and research takeaways remain for the user.
