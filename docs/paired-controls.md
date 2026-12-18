# What changes when a controller waits for ranking?

[Interactive comparison](https://modaxiansheng.github.io/AirDive/#controls-study) · [72 measurements](../results/paired-controls.json) · [Full Base comparison](base-comparison.md)

On six selected starts per suite, Joint and the controller that waited for ranking both solved four starts in each suite. Joint advanced toward the first task waypoint earlier in the median warm pair. Changes in total elapsed time were smaller and differed in direction between suites.

| Joint minus waiting | LIBERO Base | LIBERO-PRO |
|---|---:|---:|
| Median change in first motion | −71.69 ms (5 pairs) | −33.65 ms (4 pairs) |
| Median change in task progress | −71.69 ms (5 pairs) | −33.65 ms (4 pairs) |
| Median change in total time | −0.0635 s (5 pairs) | +0.0125 s (5 pairs) |
| Starts without task progress, Joint / waiting | 0 / 0 | 1 / 1 |
| Native success, Joint / waiting | 4/6 · 4/6 | 4/6 · 4/6 |

These are small, selected development samples. We used one starting episode per task and ran each condition once. Timing differences include normal variation in the model, simulator and host. This study cannot establish performance on held-out tasks or a population-level speed advantage.

## What we changed

Each suite used one A800 with a frozen Qwen3.5-4B process and software rendering. Each start has six native runs with a matched observation signature, instruction and reset state. The order rotates so that each condition appears once at each position in its suite. The 12 starts come from existing development panels. They add no trials to the 2,000 Base or 8,000 PRO denominators.

| Key | Condition | Success, Base | Success, PRO |
|---|---|---:|---:|
| live | Joint can act while the ranking request runs | 4/6 | 4/6 |
| barrier | Wait for the reply before starting control | 4/6 | 4/6 |
| fixed | Issue a request and use a fixed skill order in place of its ranking | 4/6 | 4/6 |
| rule | Use the same fixed order with no inference request | 4/6 | 4/6 |
| no_prefix | Suppress the proposed early source approach | 4/6 | 4/6 |
| pose | Earlier pose controller with several components changed together | 4/6 | 1/6 |

In the live condition, scores affected skill ordering in one Base run and four PRO runs. Joint and fixed order produced identical command sequences across all 12 starts. The sample gives no evidence of a success gain from ranking. The three extra PRO successes against the pose controller cannot be attributed to a single component.

## How to read the clocks

- First motion is the first measured net displacement of at least 1 mm from rest. The robot may still be clearing its view.
- Task progress requires at least 1 mm toward a task waypoint during an action other than a hold or camera clearance. This does not verify object movement.
- The first two clocks start after reset. Total time includes environment creation, reset, inference waits, control and thread completion. It excludes model loading, result extraction, shutdown, auditing and writing records. Model startup took 12.59 s for Base and 12.51 s for PRO.
- The first model request occurred on Joint in Base and waiting in PRO. We exclude the entire first group from warm timing comparisons, then exclude pairs missing either event. The paired statistic is the median of within-start differences. Native success uses all six starts per condition. A missing event is stored as null.

Run `python3 scripts/verify_controls.py` from the checkout to verify the public summaries, pair identities, ordering and counts. Input digests allow matching within these records. The public table omits raw simulator frames and model logs.
