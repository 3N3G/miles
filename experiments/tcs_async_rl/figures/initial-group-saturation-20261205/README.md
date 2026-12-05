# Full-credit answers within original-weight training groups

The first64consumed groups contain512answers on64distinct questions. All decoded tokens use the original weight publication0. This is training-eligible easy/medium data, not the held-out test. Each group has eight answers.

|Answers scoring7/7|Groups|Percent of64groups|
|---:|---:|---:|
|0|47|73.44%|
|1|1|1.56%|
|2|3|4.69%|
|3|2|3.13%|
|4|2|3.13%|
|5|0|0.00%|
|6|3|4.69%|
|7|3|4.69%|
|8|3|4.69%|

A75%cutoff means6–8full-credit answers and flags9of64groups:5proof-writing and4proof-strategy. A7/8cutoff flags6groups. Requiring8/8flags3groups. Zero full-credit answers does not imply zero rubric scores or zero within-group variance.

Adding the existing32-answer original-weight development screen expands original-model coverage to70of236eligible questions. Using all available original answers per measured question, observed cutoffs75%,87.5%,90%and100%flag11,7,6and3questions respectively. The75%candidate removes6writing and5strategy questions. It leaves109writing and116strategy questions. The166questions without initial grades are unclassified, not proven unsaturated. No cutoff or new training subset has been selected.

This audit uses original weights only. Later training scores do not determine initial saturation. Observed proportions from eight responses have substantial sampling uncertainty. Different numbers of observations in the supplementary screen are documented. The actual two source rollout SHA256values match the existing verified archive index.

[Figure](initial-group-saturation.png), [exportable SVG](initial-group-saturation.svg), [counts](group-counts.csv), and [provenance and individual groups](distribution.json).

Reproduce from the preserved run and original screen with `python -m experiments.tcs_async_rl.group_saturation --training <training-run> --baseline <original-screen> --output <directory>`. Matplotlib is needed for the figure.
