# First motion and task progress on 200 paired starts

[Interactive comparison](https://modaxiansheng.github.io/AirDive/motion.html) · [400 trial records](../results/base-motion.csv) · [Controller modes](joint-libero.md) · [Recompute](../scripts/check_motion_pairs.py)

This development study used the same starts in both conditions. The robot solved the same 189 of 200 starts. Reusing the same observation and dispatching before a pending reply reduced first-motion P95 in this sample. Progress toward a task waypoint took about 1.54 seconds at P95 in both conditions.

| Measure | A · Wait when needed | B · Reuse and dispatch |
|---|---:|---:|
| Native success | 189/200 | 189/200 |
| First motion P95 | 101.86 ms | 75.85 ms |
| Progress P95 | 1,534.70 ms | 1,536.86 ms |
| First motion by 100 ms and eventual success | 177/200 | 186/200 |
| Progress by 100 ms and eventual success | 112/200 | 120/200 |
| Full trial P95 | 18.87 s | 18.24 s |
| Model requests | 200 | 200 |
| Rankings used for dispatch | 5 | 2 |
| First motion P95 after removing each session's first pair | 101.94 ms | 76.08 ms |
| Progress P95 after removing each session's first pair | 1,535.46 ms | 1,537.17 ms |

## Design

Each of four Base suites contributes ten tasks and five initial states per task, numbered 13 through 17. Each state index has a separate A800 SXM4 session. Each session covers all 40 tasks, with five AB and five BA pairs per suite. Input checks include the settled state, instruction and initial visual observations. Trials use seed 2026, 384-pixel observations, the simulator's success signal and a 20 Hz control clock. Each of the five sessions starts with A. The warm comparison keeps 195 pairs. All five starts per task have appeared in earlier work, so this comparison cannot establish generalization to unseen instances. It is separate from the [full 2,000-trial evaluation](base.md).

Both conditions request the same frozen Qwen3.5-4B ranker. A waits when a visual decision requires ranking. B can reuse the previewed drawer geometry on the same observation. B checks once for a reply at dispatch and uses the registered skill order if the reply is still pending. This comparison measures both modifications together. The action sequences were identical on 195 pairs.

## Timing and limits

First motion counts at least 1 mm of end-effector displacement, including camera clearance or drift on a hold. Task progress requires at least 1 mm toward a task waypoint and excludes clearance and holds. Task command records issuance separately. All 400 trials had measured motion and progress. Quantiles interpolate linearly over all observed times, including unsuccessful episodes. A deadline applies to the timing event. The task can finish later. At 100 ms, B gained ten timely successes and lost one for first motion. For task progress, B gained nine and lost one.

A post hoc sensitivity check resampled ten tasks with replacement within each suite, carrying all five paired starts together. Across 10,000 draws with seed 20261219, the middle 95% of B minus A P95 differences ranged from −86.78 to +0.18 ms for first motion and −15.87 to +29.10 ms for progress. This describes variability under task resampling. It does not cover new machines or independent model sessions.

## Reproduction

Run the following commands from the repository root with Python 3.10 or later. The first verifies the CSV against the browser data and prints the full and warm summaries. The second uses NumPy for the task resampling check.

```sh
python3 scripts/check_motion_pairs.py
python3 scripts/motion_resample.py
```

The CSV contains per-trial timing, outcome, order, model-use indicators and digests of paired inputs and action sequences. No simulator or model is required for these calculations. The digests let readers compare equality across records. They do not independently verify the underlying simulator execution.
