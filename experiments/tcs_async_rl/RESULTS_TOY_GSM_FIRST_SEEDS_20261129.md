# Both matched toy losses improve on GSM8K

Historical native-inference results. The [completed common-reference comparison](RESULTS_TOY_GSM_COMMON_REFERENCE_20261129.md) gives the final six-policy comparison.

Six fresh Qwen2.5-0.5B-Instruct trials improved over their own initial development scores. Mean gains were5.47 percentage points with group relative policy optimization (GRPO) and6.51 with clipped importance sampling policy optimization (CISPO). These results do not establish a winner.

Each trial used one MI350 GPU for27.6–27.8 minutes, including startup, evaluation and saving. Both losses used32 questions times eight answers per update, learning rate1e-6, full sampling support and the same7217 training/256 development questions. They completed112–149 optimizer updates. The official test remained unread. Each run started from the same pinned weights and used the exact numerical answer checker.

| Seed | GRPO correct, initial → final | CISPO correct, initial → final |
|---|---:|---:|
|1701|166 →184|166 →183|
|1702|164 →180|168 →186|
|1703|175 →183|173 →188|

Paired problem-bootstrap95% intervals for gain range from−1.56 to12.89 points across individual runs. The three-observed-seed bootstrap intervals are3.13–7.03 points for mean GRPO gain and5.86–7.03 for CISPO. Three seeds give limited precision. Initial weight digests match, but greedy inference changes12–25 correctness decisions between baseline pairs. The common numerical reference subsequently matched all256 initial token sequences. Small loss differences remain unresolved.

One randomly selected improvement illustrates an actual calculation change. Both models first omitted a$100 internet bill and answered$1663. After training, both subtracted it and answered$1563. Random regressions also remain. GRPO changed a correct three-tank answer to zero. CISPO changed five oranges to three. Selection rules and full transcripts accompany the aggregate results.

Entropy declined in both losses. Reference divergence remained finite and increased more with CISPO. These diagnostics do not yet identify a plateau. Longer matched trials and the learning-rate screen are complete. The linked common-reference report supersedes this early comparison. Every source transcript, checkpoint inventory and W&B scalar was verified. Checkpoints were inspected, not reloaded.

[Plan](PLAN_TOY_EXPLORATION_20261129.md) · [Source evidence](evidence/toy_trials/) · [Raw examples](evidence/toy_first_pair_changed_examples_20261129.json) · [Plot and artifact receipt](evidence/toy_gsm_first_seeds_publication_20261129.json)

Plot captions: paired-gains shows final-minus-initial accuracy for every seed, with95% resampling intervals over256 questions. Accuracy-time shows actual evaluation completion times, including startup and saving overhead. Its vertical axis is55–80%. Entropy-updates shows concentration during training. Reference-kl-updates shows estimated divergence from the frozen initial policy. Each curve is one seed. Colors identify the loss in every panel.
