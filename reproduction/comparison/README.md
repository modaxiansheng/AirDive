# Two development runs on one roster

This extract reconstructs Table 2, Figure 8 and Table 11 of the anonymous AirDive study. It contains 54 matched entries with one run per implementation. It has no independent benchmark credit. Use the Python standard library from this folder.

```sh
python3 -IBS check.py
python3 -IBS check.py --csv dimensions
python3 -IBS check.py --csv transitions
python3 -IBS check.py --csv timeline
python3 -IBS check.py --tex AirDive_ICML2027.tex
```

The last command is optional. Supply the matching manuscript file as plain text. The standalone script checks selected numerical content. The complete package also checks the source digest.

## Reading matched.csv

Each row has one capability, one code group and observations from both implementations. The order follows the first release. Entries were linked before anonymization using the suite, configuration, seed, layout and action budget. Identifiers, seeds and layouts are omitted. The earlier 54 entries are reused here. Counting this file and the first panel separately would duplicate their original runs.

- Original (A) ran first. Revision (B) was developed using observations from A. The task group has changes in dispatched task files. Wrist denotes two inputs routed to a revised wrist check in the shared client. Other denotes the remaining inputs. Shared logic and instrumentation changed. Equal task-file bytes do not establish equal policies.
- The indicator grippers_equal compares both initial targets and both measured openings across implementations. For reset_rgb the only comparable recorded image digests are tied to a specific camera at step zero on the imitation input. At least one differed. Unknown means the records cannot establish whether the pixels matched. This comparison is separate from the fourteen-run reset audit.
- Success is the binary final native verdict. Event times are integer microseconds rounded from warm host measurements. The event names denote dispatch, first target change and first qualifying feedback. Feedback requires target and measurement departures on the same coordinate. A blank denotes no event. The five-second decision was checked for consistency before and after rounding.
- The four illustrated input names come from the original exceptions table. Their distinct A feedback times at three decimals, including one absent event, permit matching in the released extract. The four entries are all those switching from missing or late feedback to feedback strictly before five seconds.

## Calculations and scope

Missing feedback fails the deadline and joint criterion. P95 uses only observed events, with linear interpolation at zero-based index 0.95 times the sample size minus one, i.e. 0.95(n − 1). We also compute P95 on the common set and the median of individual B minus A changes on this set. A difference of percentiles does not give this median.

For each endpoint, average the two configurations per generalization task, average tasks within a capability and weight the five capabilities equally. Here every generalization task has exactly two rows. The direct mean of its 24 rows gives the same dimension rate. The other dimensions have one row per task. Each row thus weighs 1/120, 1/30 or 1/40, depending on dimension. The three engineering targets require success strictly above 60% under this weighting, at least 52 timely responses and observed feedback P95 below five seconds.

The script checks arithmetic on extracted events. It cannot authenticate raw runs, independently reconstruct the roster join, recover pixels, retest thresholds or estimate causal effects. The revised records contain more detailed action logging. The two number-arrangement configurations share a program name and have separate records. During review, the authors corrected a local check that expected one record for this name. The corrected check requires both configurations. It leaves the controller, measurements, verdicts and inclusion rules unchanged. Both panels are development data with prior exposure. No timing or success claim extends to the full benchmark.
