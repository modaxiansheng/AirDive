# LIBERO-Plus · Joint development sample

The Joint policy succeeded on **164 of 280 jobs (58.57%)** across two device segments. The conditional text rewrite policy succeeded on **227 of the same 280 jobs (81.07%)**. Joint gained two successes and lost 65. Both policies succeeded on 162 jobs and both failed on 51. These results cover a stratified development sample of 40 tasks and seven perturbations. They do not estimate performance on the full collection or on unseen tasks.

[Completed rows](plus-completion.csv) · [Original checkpoint](checkpoint/plus-joint.csv) · [Reference panels](checkpoint/plus-panels.csv) · [Job list](../configs/smoke/plus280.jsonl)

## Accounting

The original run scored 151/262 before an interruption on job 263. Its checkpoint retains that attempt as an unscored technical error. The continuation used a different device, began with the same job and scored 13/18. Job 263 succeeded on the second attempt. The completed table contains one verdict per scheduled job. The technical error remains in the attempt history and contributes no extra trial.

The comparison uses the **development** group in the [conditional rewrite evaluation](../docs/plus-panels.md). The earlier skill-ranking experiment used the same job list with different outcomes. The acquisition audit matched initial states, instructions and visual inputs to the development reference. The released tables allow a job-level join and arithmetic checks. Rechecking the simulator inputs and native verdicts would require the original observations and traces.

| Segment | Success | Ranking used / called | No command | No motion | No progress | Motion P95 (ms) | Progress P95 (ms) | Median episode (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial | 151/262 | 71/262 | 42 | 36 | 61 | 444.88 | 1,759.68 | 13.24 |
| Initial · cold | 0/2 | 0/2 | 0 | 0 | 0 | 94.55 | 1,139.21 | 14.88 |
| Initial · warm | 151/260 | 71/260 | 42 | 36 | 61 | 445.66 | 1,760.04 | 13.21 |
| Continuation | 13/18 | 5/18 | 3 | 3 | 4 | 592.20 | 1,129.34 | 14.53 |
| Continuation · cold | 7/8 | 2/8 | 1 | 1 | 1 | 710.34 | 1,068.01 | 14.53 |
| Continuation · warm | 6/10 | 3/10 | 2 | 2 | 3 | 351.07 | 943.66 | 14.63 |

First motion records the first returned hand displacement of at least 1 mm after policy start. It can include hold drift or movement to clear the view. Of 45 trials without a non-hold command, 39 had no motion and six recorded drift during a hold. Another 20 moved to clear the view without registering task progress. The progress clock excludes holds and view clearing. A recorded progress event alone does not establish task success.

P95 uses linear interpolation on available measurements within a segment. The motion percentiles use 226 and 15 observations respectively. The progress percentiles use 201 and 14. Blank times indicate missing events. Small subgroups, especially cold starts, offer limited evidence about latency tails.

| Segment | First motion by 100 ms and success | Progress by 100 ms and success | Episode by 20 s and success |
|---|---:|---:|---:|
| Initial | 62/262 | 26/262 | 101/262 |
| Continuation | 6/18 | 4/18 | 11/18 |
| All scheduled jobs | 68/280 | 30/280 | 112/280 |

Deadline counts use all scored jobs in the row. A cold trial is the first episode in a service session. The table records service startup separately. The policy clock starts after reset and the full episode clock includes reset. Both omit service startup. The change of device, session mix and job mix prevent a controlled timing comparison between segments.

## Paired outcomes by perturbation

| Perturbation | Jobs | Reference | Joint | Gains | Losses | No motion |
|---|---:|---:|---:|---:|---:|---:|
| Background | 40 | 38 | 35 | 1 | 4 | 1 |
| Camera | 40 | 33 | 28 | 0 | 5 | 4 |
| Language | 40 | 28 | 17 | 0 | 11 | 15 |
| Layout | 40 | 30 | 18 | 0 | 12 | 1 |
| Lighting | 40 | 36 | 18 | 1 | 19 | 12 |
| Sensor noise | 40 | 28 | 21 | 0 | 7 | 6 |
| Robot pose | 40 | 34 | 27 | 0 | 7 | 0 |

## Recompute

From the repository root, run these commands with Python 3.10 or later and the standard library.

```sh
python3 scripts/verify_plus_completion.py
python3 -m unittest discover -s tests -p 'test_plus_completion.py' -v
```

The [verifier](../scripts/verify_plus_completion.py) checks file digests, the ordered roster, development-panel membership, the original 262 verdicts and their published clocks, the interrupted attempt and all 28 suite-by-perturbation cells. It prints totals, segment statistics, cold and warm subsets and seven perturbation summaries.

In the CSV, `position` is one-based. `checkpoint_status` describes the earlier log, while `success` describes the one scored result for the job. `called` records a ranking request and `used` records whether the ranking informed dispatch. The fields `first_step` and `first_phase` describe observed first motion. Times use the units in their column names.
