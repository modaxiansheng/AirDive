# RoboDojo coverage and supplemental attempts

> Update, 25 December 2026: the final score counts the 118 unresolved slots as failures and is 62.29%. The programs and the outcome of every start are now in [controllers/robodojo](../../controllers/robodojo/README.md). The text below describes the audit of 21 December.

The original frozen-program run stopped with **6,182 of 6,300** scheduled outcomes verified. The audit at 2026-12-21 04:35:29 UTC counted 3,844 successes, 2,338 scored failures and 118 unresolved slots. The five-capability benchmark score remains unavailable. Only the verified subset has a raw episode fraction (3,844/6,182). Unresolved slots carry no verdict.

## Original run

- `slots.csv` covers all 6,300 scheduled slots. Its local labels can join the tables here only. A covered slot has an accepted verdict in the audit, which includes accepted replacements. The file reconstructs coverage from the schedule and the unresolved list. The audit provides wins by capability, so this release leaves individual original success flags unspecified.
- `capabilities.csv` reports the five groups separately. For each group, divide verified wins by scheduled slots to get a lower bound. Add unresolved slots to wins to obtain the upper bound. Averaging the five bounds gives 62.294444% to 64.322222%. These are possible completions of fixed denominators. They carry no probability or confidence level.
- `timing.csv` transcribes measured counts, missing counts and quantiles from the original audit. Metric suffixes give units. Motion was observed for 6,143 outcomes, with P95 17.776 seconds and 39 missing measurements. A command sent or a first non-hold action may precede measured motion. Keep missing times distinct from zero. The two under-five-second counts in `summary.json` refer to observed motion and its intersection with success.
- This fixed-program protocol uses a frozen segmentation model. Earlier development pilots and the previous checkpoint of a different controller are separate studies.

## Independent supplement

The snapshot at 2026-12-21T04:36:44+00:00 includes exactly one row per original gap. Of 118 slots, 32 have a verified outcome (6 successes), 17 have recorded issues without a verdict and 69 remain pending. **No supplement contributes to the original score.** All entries have `formal_credit=0`.

`supplement.csv` separates 30 previously blocked slots from 88 others. The status describes each slot at capture time, not every retry. A verified status records binary success. Missing verdicts and missing measured times are blank. A reset marked `reset_log_only` was classified from a log. The other issue codes refer to reset, feedback, computation, process or stability failures, or unknown status. Pending includes slots without a conclusive attempt. This selected set cannot estimate the full benchmark performance.

## Verification

Run `python3 -IBS check.py` with Python 3.9 or newer. The check uses only the standard library. It verifies the manifest, schedule coverage, group arithmetic and bounds, the overlap of supplemental rows with the unresolved set, and the separation of credits. It cannot reconstruct private receipts, rerun the simulator or independently regenerate the original quantiles. No instructions, task names, original identifiers, workspace paths, hardware assignments or raw process logs are included.
