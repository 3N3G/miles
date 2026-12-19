# Did the model learn new proof steps?

**Some answers contain useful new work. None of the ten newly scoring questions earned credit for its central proof step.** Nine questions had just one 1/7 answer after training. The tenth had two. The other 69 answers scored zero.

We compared Qwen3.5-4B before and after 15 reinforcement learning updates on 64 hard validation papers outside training. Each model gave eight answers per question. GPT-6 Luna graded final answers against the same reference and rubric. Qwen never saw the reference. We inspected the answers after seeing the scores. This review cannot establish a change in the model’s underlying success rate on any question.

[Training](STRATEGY_TRAINING_DETAILS_20261219.md) also rewarded incomplete arguments. One answer earned 2/7 despite assuming a solver that returns one negative cycle could find every cycle.

**Example from the auction question.** A mechanism may drop the last of $r$ profitable trades. How much welfare can it lose? Original answer 476 said it needed a tight bound. Trained answer 475 derived $d_r \le \operatorname{OPT}/r$ because the last trade’s surplus is the smallest. This is correct for $r>0$. It earned 1/7. The model still assumed that low trade counts were harmless on average. Rare outcomes could carry much of the expected welfare.

**A scoring inconsistency.** On disk graphs both answers gave the same conditional running time and lifting argument. Both assumed an unproved width bound. The judge used that gap to deny the original point but treated it separately for the trained answer.

Two validation questions lost their only point. The crossings contributed **9 of 22 net extra points**. The full mean changed by +0.043/7, with a 95% paired interval of −0.002 to +0.086.

[All ten gains, both losses and one fitting case](STRATEGY_FIRST_CREDIT_DETAILS_20261219.md) · [Original comparison](STRATEGY_COMPARISON_20261219.md)
