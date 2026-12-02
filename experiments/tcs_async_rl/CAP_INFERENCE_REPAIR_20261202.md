# Cap continuation: reward-request failure repair

The approved [cap continuation plan](CAP_PENALTY_RUN_PLAN_20261130.md) owns the research protocol and total resource bounds.
This operational repair preserves model, data, prompts, rubric reward, metrics, sampling and sealed cohorts.
The standing inference-repair authorization covers its diagnosis, validation and remaining-budget replacement.

## Observed failure

AMD580308 ended FAILED/1:0 after4h41m35s on eight GPUs.
The actor completed14 finite updates137–150. Actual publication records cover137–149.
Both existing direction probes140 and150 have positive same-batch surrogate gain.
At13:33:10UTC, a single reward HTTP502 ended the asynchronous rollout worker.
Its cause was a provider HTTP400 receipt. The client did not retain provider error fields.
The failed request has10685 candidate characters and an8192-token verdict budget.
Its saved request ID isreq_f2ce07a5e00f4dc998b84820b3770f6e.
Do not infer a context limit, GPU fault or exact provider rejection reason from the status alone.

The single-final-checkpoint policy saved no new checkpoint before this exception.
All14 updates are therefore unavailable as resumable training state.
Source136 remains intact locally and in its verified Box backup.
Preserve the failed run, every used configuration, original grade/attempt receipts and terminal scheduler state.
Finalize its native W&B history and immutable artifacts before transferring service ownership or spending.

## Repair and validation

1. Retain only allowlisted provider error fields in failed receipts, never request headers, credentials or arbitrary error messages.
2. Make at most one exact-payload diagnostic request for the failed400, using the same model, effort, prompt and shared ledger.
   It has no prior valid verdict. Preserve the original failure and any diagnostic response separately.
3. Use the observed result to implement bounded failure-only retries. Never reroll a valid grade or substitute zero for an infrastructure error.
   Keep all failed receipts and conservative reservations. Cached valid grades retain their exact bytes.
4. Add opt-in driver protection that saves the last fully completed optimizer state when rollout retrieval fails.
   Save rollout/data state first and synchronize the actor save before re-raising the original error.
   Do not checkpoint a partially failed optimizer update or alter the normal successful path.
5. Validate retry/cache/error-redaction behavior and driver save ordering with targeted CPU tests.
   Record exact implementation, tests and the replacement config before GPU submission.

## Remaining allocation and replacement

The12-hour training ceiling contains43200 node-seconds. The failed allocation used16895.
At most26305 seconds remain. Request no more than7h18m00s for the replacement.
Request its final save45 minutes before that new allocation's limit, or sooner at the existing22USD/space guards.
Keep the25USD cumulative judge ledger without resetting it. The optional final screen remains at most2h on eight GPUs.

Restart from the same source136, since no newer complete model/optimizer/data checkpoint exists.
Use a new config, checkout, output directory, job receipt and W&B run.
Copy the closed ledger byte-for-byte and preserve all cached judging provenance.
Change only operational paths, remaining-time limits and explicitly documented failure-recovery controls.
Do not edit the submitted or completed configuration.

## Results

Diagnosis is in progress. No replacement job or diagnostic paid request has been submitted at this record's creation.
