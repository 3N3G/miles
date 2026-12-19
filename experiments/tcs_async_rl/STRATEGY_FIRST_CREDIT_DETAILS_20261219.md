# How much evidence supports each first point?

The [first-credit review](STRATEGY_FIRST_CREDIT_20261219.md) covers every question that crossed zero in either direction. The original model got eight zeros on 36 validation questions. On 26 it still scored zero throughout after training. The ten remaining questions account for 11 new points. Eight points came from identifying an obstacle.

## Sensitivity to the definition of success

This table counts validation questions out of 64. Each model gave eight answers per question. Gains and losses count questions that crossed the stated threshold. We chose these descriptive checks after seeing the results. They use the same answers and provide no independent replication.

| Threshold per question | Original | After 15 updates | Gained | Lost |
|---|---:|---:|---:|---:|
| At least one positive answer | 28 | 36 | 10 | 2 |
| At least two positive answers | 18 | 20 | 6 | 4 |
| At least one answer worth 2/7 or more | 10 | 11 | 3 | 2 |
| At least one answer worth 3/7 or more | 2 | 2 | 1 | 1 |
| At least one answer worth 5/7 or more | 0 | 0 | 0 | 0 |

With one positive answer among 16 draws, the two groups must differ on whether they earned any credit. Selecting gains then selects the group containing that one answer. The group comparison does not show that the model acquired a skill. The original [paired analysis](STRATEGY_COMPARISON_DETAILS_20261219.md) used all scores on all 64 papers. It counted three answers with central credit before training and two afterwards.

## What earned credit

These are my judgments after seeing scores. I checked the credited passages, rubric decisions and corresponding claims across the eight original attempts. I did not independently solve the papers, change any grade or commission a new judge. Numbers below identify answers in each screen. They pair questions, not identical sampling paths.

**Two concrete calculations look useful.**

- **Two-sided recruitment, 475.** Original 476 recognized that the marginal loss needed a relative bound. Trained 475 gave the missing inequality. For decreasing surpluses, $d_1+\dots+d_r\ge r d_r$. The bound holds even when the mechanism keeps every trade. The answer incorrectly treated quantile probabilities as equalities even with atoms. It also failed to bound expected lost welfare relative to expected optimum.
- **Graph coloring, 112.** Original 114 compared the exponents but missed a growing factor. Trained 112 explicitly absorbed it using $0.1974635+o(1)<0.19747$. The sparse exponent is 0.19746999976698 from the supplied constants. The model wrote 0.197471 and incorrectly dismissed that difference. It also applied a high minimum-degree result to a high maximum-degree graph.

**Two answers identified a more specific obstacle.**

- **Sparse induced subgraphs, 191.** Originals 185 and 186 flagged large bags. The trained answer called the selected subset itself “unbounded” and separately discussed the information needed to connect partial solutions. It asserted a compact representation without proving one.
- **Local correction, 217.** Original 216 already noticed the correction radius could be too small. The trained answer added that a polynomial on one restriction need not determine its value at an arbitrary point. It supplied no consistent way to identify a global candidate.

**Six gains have weak evidence for new reasoning.**

- **Disk graphs, 31.** Original 31 explicitly gave $f(\varepsilon)|V|^c$ with $c$ independent of accuracy. It invoked the same lifting rule as trained 31. The judge rejected the original for an unsupported width bound, then accepted the trained argument conditionally despite that same gap.
- **Low-acceptance agreement tests, 208 and 215.** Both trained answers connected covers to subgroups of each small index. Several originals, including 210, already stated this goal. Some originals confused arbitrary subgroups with normal ones. Neither credited answer explained why simply passing to a deeper subgroup would not suffice.
- **Cardinality sketches, 298.** The trained answer said a mask could shift the relevant core. Original 297 already described how the core could vary across subsets. Neither explained how to preserve progress when several cores are available.
- **Eigenvalue estimation, 305.** The trained answer named off-diagonal information and adaptivity. It assumed independent queries in its calculation. It never explained how conditioning on previous answers changes the argument. Original 305 also asserted that scalar observations suffice.
- **Online scheduling, 401.** The trained answer explicitly contrasted local decisions and the global certificate. Original 406 already discussed local increases and previous jobs. Neither derived the effect of inserting a job on the costs of earlier jobs.
- **Ising perceptron, 412.** The trained answer mentioned error accumulation but changed the prompt’s floor from $e^{N\delta}$ to $e^{-N\delta}$. Like original 412, it failed to explain the effect of a tiny surviving fraction on the logarithm.

## Checks in the other direction

On Fréchet distance, original 71 flagged interference between pieces and bridge oscillation. Several trained answers also mentioned oscillation. On three-edge coloring, original 480 gave the outline of a bridge parity contradiction. Trained 481 invoked parity without supplying the argument. Each question fell from one 1/7 answer to eight zeros.

The separate **fitting** panel had one gain from eight zeros. The monotone contraction question reached training twice. Trained 528 earned 2/7 for preserving order and a distance bound with some coordinates fixed. Originals 528 and 532 received zero despite similar observations. Neither side justified the recursive construction. This case contributes nothing to the validation comparison.

[Scores, credited items and answer indices](evidence/strategy_first_credit_20261219.json) · [Counting code](strategy_first_credit.py) · [Full formatted answers, references and judge archives](STRATEGY_COMPARISON_DETAILS_20261219.md#examples-and-verification) · [Training example and reward](STRATEGY_TRAINING_20261219.md)
