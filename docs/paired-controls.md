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

## Does model ranking change the outcome?

We repeated the six conditions on 12 more starts from existing development schedules. We chose starts where ranking had been used before, balancing tasks and breaking ties by a stable hash. Success was excluded from selection. Of 1,800 Base and 7,200 PRO starts in the sampling pools, 48 and 768 had previously used ranking. We sampled six per suite.

| Joint relative to fixed order | Original timing study | Previously ranked starts |
|---|---:|---:|
| Model scores used by Joint | 5/12 | 11/12 |
| Order of skill attempts changed | 5/12 | 11/12 |
| First skill tried changed | 5/12 | 6/12 |
| Final skill changed | 0/12 | 0/12 |
| Native outcome changed | 0/12 | 0/12 |
| Identical command sequences | 12/12 | 11/12 |

Both controllers request a ranking. Fixed order ignores the reply. In the second sample, six starts exhausted the available skills without selecting one, three progressed but failed, and three succeeded. The only difference in command sequences between Joint and fixed order occurred on the first Base start, where the controllers held for different numbers of steps. No gain in native success from ranking was observed in either sample.

The two studies have distinct starts. Four starts in the second study reuse tasks from the first, and five reuse instructions. Each six-way comparison matched on reset state, instruction and observation. Observation digests differ from the older benchmark runs on those scheduled jobs. The two samples differ in composition and support within-start comparisons only. Neither study increases the size of a benchmark.

[Explore the comparison](https://modaxiansheng.github.io/AirDive/#ranking-study) or inspect [the aggregates](../results/paired-ranking.json). Run `python3 scripts/verify_ranking.py` to check the published counts and timing summaries. The second study releases aggregate data only. Its raw trajectories cannot be reconstructed from the summaries.
