# Positive demonstrations and brief planning

The audited3B screen still produces invalid subset choices and early give-up. One randomly selected easy example starts with all ten cards, then deletes cards after each rejection. The old worked example itself starts with an invalid ten-card sum. This suggests an anchoring problem. It does not prove the example caused the behavior.

Test countdown_positive_reasoning_v1 against the already frozen check-only probe's prompt. Remove the incorrect worked attempt. Show two correct demonstrations with brief arithmetic planning, then one check call. One uses31*(6+34)-72=1168. The other uses(35-13)*(72-16)=1232. Both are unused fresh training candidates. Exact enumeration and the verifier validate their four-card solutions. Their pairs are absent from optimized training, fresh development and every supplied protected evaluation file. Preserve the full previous environment source byte-for-byte and its original demonstration JSON.

Allow at most100 words of planning before each tool call. Keep the256-token per-turn cap,4096-token trajectory budget,40 calls, reward version3, model, seed and temperature1/full-support sampling. The two check-only probes have identical384 development tasks and no optimizer steps. No supplied Countdown evaluation is used. The unused training-file membership is also identical.

Compare exact solves, valid calls, caps and token counts. Add within-trajectory normalized-expression repetition and unique valid-expression counts. These distinguish real search from repeating one wrong expression. Read every successful expression and randomly selected failures. Prompt selection uses fresh development results only. One stochastic trajectory per question leaves sampling uncertainty.

Request at most30 minutes on one MI350 GPU for the new prompt probe, after a reservation becomes available. It remains within the original twelve-hour/eight-GPU authorization. Preserve the original probe, every used configuration and all outputs. A positive result qualifies a prompt for subsequent RL. It is not evidence that RL improved a model.
