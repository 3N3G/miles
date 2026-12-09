# Medium/hard training launch, December 8

The user authorized submission with “submit then.” AMD accepted job602200.
It is queued for priority. No model answer or optimizer update has run yet.
The selected recipe and held-out exclusions passed the actual AMD preflight.

- Original Qwen3.5-4B, revision851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a.
- All2499eligible questions:216medium and2283hard. All FOCS/STOC2026questions remain excluded.
- Eight answers per problem. Each optimizer update consumes32retained groups,256answers total.
- Reject eight exact zeros or at least seven scores>=5. Advance to a fresh problem. Keep original0–7rewards.
- Async CISPO, learning rate1e-6, temperature1,top-p1,top-k−1, thinking enabled,90000output tokens.
- One12-hour allocation on eight MI350GPUs. Two train; six form three rollout engines. Keep the one-hour final-save margin.
- GPT-6Luna/high with the existing labeled-reference v5 prompt. No judge or reward change.

Twelve live source controls passed: four references scored7/7, and all eight
empty/irrelevant answers scored0/7. These are schema/reference checks, not an
independent calibration of mathematical grading. No new generated-answer screen
or learning result is claimed. The known judge limitations remain.

The new storage path archives raw solutions before grading, then separate grades
and provider/rubric receipts with matching example IDs. All24control archives
passed full streamed restoration. Finalization drains the scorer and preserves
the original final checkpoint in GCS before the results export. Historical
Hugging Face and Box artifacts remain preserved.

The deterministic supervisor owns the scorer, reward-tunnel controller and save
guard. Allocation and training-completion hooks target this existing task.
A separate observer records compatible queue forecasts hourly without waking
the agent or changing a job. After allocation, audit startup and the first
optimizer update, then continue the authorized two-hour deep reviews.

The [verified submission evidence](evidence/medium_hard_submission_verified_20261208.json)
owns process identities, actual control scores, pinned GCS receipts and the
launch snapshot. The [frozen plan](PLAN_MEDIUM_HARD_GROUP8_20261208.md) and
[used configuration](rl_medium_hard_group8_v1.json) are preserved at source
commit a2461f89fc14c2370997a247f54ce99d23a35522. The optional evaluation-panel
proposal remains unselected. No additional evaluation GPU job was submitted.
