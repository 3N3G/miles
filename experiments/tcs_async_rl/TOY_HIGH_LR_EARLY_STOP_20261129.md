# Clean quality-stop for the higher-rate GRPO screen

The1e-5 GRPO trial's initial development score was170/256. It fell to146/256 after20 updates and99/256 after40. Native optimizer steps and gradients remained finite. Random raw answers show genuine reasoning mistakes with correct numeric grading. This is a model-quality failure, not a judge or reporting exception.

Stop this session's trial574980 through its existing save-trigger sentinel. Preserve all results and save the current checkpoint. Its original configuration permits at most30 minutes and remains unchanged. Record the actual stop boundary and allocated time. Do not report the intermediate40-update score as the final saved score.

The matched CISPO screen is still running. Retain its bounded allocation while inspecting the same metrics. If its post40-update evaluations also remain at least ten percentage points below its own baseline, request the same clean stop. Otherwise let its original allocation finish. These are exploratory adverse-outcome decisions made after seeing data. Do not present their unequal final durations as a time-controlled loss comparison. Use only measured points inside a common time budget for that comparison.

This finding rejects this rate under the current unregularized setting as a GRPO default. It does not rule out intermediate rates, stabilization methods or CISPO. The original1e-6 controls and their long-duration follow-ups remain unchanged.
