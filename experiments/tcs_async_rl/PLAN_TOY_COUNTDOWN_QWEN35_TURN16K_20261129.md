# Check whether a turn cap cuts off useful thinking

The4B stochastic screen solved39/64, with25 capped failures. Its raw failures include unfinished searches before a legal action. Test only the per-turn ceiling8192→16384. Keep the total trajectory ceiling16384, context32768,40 calls, exact64 questions, positive demonstrations, thinking, sampler and reward unchanged. This permits longer uninterrupted reasoning within the same total token budget. It does not increase that total budget.

Run one zero-update inference allocation on one MI350 GPU for at most20 minutes. Replay all rewards and inspect random failures and successes. Compare paired solve verdicts and actual allocated duration, including initialization. Also record evaluation duration separately to diagnose startup costs. A single stochastic draw and runtime variation limit this comparison. Do not claim a reliable prompt or budget advantage from a small difference.

Keep the original8192-turn training qualifier unchanged. Prefer its budget unless the new screen adds at least4 solves without exceeding1.25 times the original inference allocation duration. If the larger turn ceiling qualifies, record the selection before staging main configurations. The maximum training sequence length and global response budget remain unchanged. No protected evaluation or paid judge is used.
