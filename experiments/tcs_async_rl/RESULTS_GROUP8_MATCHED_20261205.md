# Original weights versus 23 asynchronous RL updates

Mean rubric scores increased. The number of 7/7 answers stayed **155/384**.

We trained Qwen3.5-4B from its original weights on 20 easy and 216 medium TCS tasks. The run completed 23 asynchronous CISPO updates in 11 hours 8 minutes on eight MI350 GPUs. Each update used 32 problem draws and eight answers per problem. Evaluation sampled 32 answers on each of the same six easy and six medium questions before and after training. Thinking was enabled, with temperature 1, top-p 1, top-k disabled and a 90,000-token limit. GPT-6 Luna/high used the same labeled references and weighted Boolean rubrics in both screens.

| Difficulty | Before /7 | After /7 | Change | Pointwise 95% interval for change |
|---|---:|---:|---:|---:|
| Easy |5.151|5.563|+0.411|[+0.016,+1.083]|
| Medium |1.917|2.281|+0.365|[+0.099,+0.594]|

Easy full-credit counts were 121→122/192. Medium counts were 34→33/192. Capped answers fell 27→6/384. Mean output length fell 49,021→42,461 tokens.

One communication-complexity question accounts for 83.5% of the easy-score increase. Its empty capped answers fell 12→0. Among completed answers, its mean was 5.85→5.72. For the largest medium increase, cube-face representation credit rose 14→26/32 and valid-transition credit 10→21/32. The central Hamiltonian-cycle construction still earned credit 0/32 in both screens.

Raw checks included a valid affine-offset proof scored 7/7 before and after, and a failed Hamiltonian construction scored 1/7 before and after. The latter still asserts Hamiltonicity without a valid spanning ordering. Eight grade-visible answers were inspected across four paired questions. All 768 answer grades were checked against their original provider receipts.

Intervals use 10,000 paired-question bootstrap draws, seed 20261130. They describe six question means per difficulty. They are pointwise, with no training-seed or judge-error uncertainty. A prior assistant judge check matched 34/40 totals. These questions were training-eligible. FOCS 2026 and STOC 2026 remain sealed.

[Full methods and all 24 seeded raw answers](evidence/group8_matched_comparison_20261205.json). [Every rubric item and capped-answer breakdown](evidence/group8_matched_comparison_20261205.json). [Raw-proof review](evidence/group8_matched_comparison_20261205.json). [Source fingerprints](evidence/group8_matched_comparison_20261205.json).
