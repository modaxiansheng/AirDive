# What changed at the deadline?

Run the [paired analysis](../scripts/paired_deadlines.py) from the repository root with Python 3.9 or later. It validates the three CSV digests and matched rows, then prints JSON using only the standard library.

```sh
python3 -IBS scripts/paired_deadlines.py
```

A **joint success** requires a timely event and an eventual pass. For each matched pair, count verdict changes on inputs where both versions met the deadline. Then count passing inputs where only one version met it. The change in joint successes equals **shared gains − shared losses + passing entries − passing exits**. Missing events miss the deadline.

## RoboDojo development

[A and B](comparison/matched.csv) and [P](parallel/results.csv) use the same 54 previously exercised inputs. P’s zero-based row numbers index the A/B table. The timing rule requires matching feedback strictly before the deadline. Each input has equal weight here.

| Deadline | Comparison | Joint successes | Both timely | Shared gains | Shared losses | Passing entries | Passing exits |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 s | A → B | 20 → 24 | 38 | 5 | 2 | 1 | 0 |
| 2 s | A → P | 20 → 22 | 37 | 5 | 3 | 1 | 1 |
| 2 s | B → P | 24 → 22 | 39 | 1 | 2 | 0 | 1 |
| 5 s | A → B | 28 → 30 | 48 | 5 | 5 | 2 | 0 |
| 5 s | A → P | 28 → 33 | 48 | 5 | 3 | 3 | 0 |
| 5 s | B → P | 30 → 33 | 52 | 5 | 2 | 0 | 0 |

The B/P ordering depends on the deadline. Partition the 0–5 s deadline range at every observed B or P feedback time. Across the 105 resulting intervals, P leads for **2.346437 s**, B leads for **1.323689 s** and the counts tie for **1.329874 s**. These are lengths along the deadline axis. They do not measure time saved. No development episode counts toward the 6,300-episode evaluation.

## Integrating the paired counts

The technical report’s Equation 5 integrates the change in joint success rate from zero to a horizon. In the JSON, see `robodojo_development.integral_by_horizon_s`. Each trial contributes the time remaining after motion, clipped at zero for late or missing feedback. The shorter of the two remaining times is shared. Weight it by the change in verdict. A pass contributes the excess duration in its own run as an entry or exit. Add entries to the signed shared term and subtract exits.

The script sums integer microseconds in `totals_us` and independently checks the net against the difference of the two joint areas. It divides each term by 54,000 for `ms_per_input`. Round only the final values to reproduce Table 6.

| Comparison | Horizon | Shared | Entries | Exits | Net (ms/input) |
|---|---:|---:|---:|---:|---:|
| A → B | 5 s | 117.41 | 45.88 | 2.48 | +160.81 |
| B → P | 2 s | −22.34 | 4.21 | 4.92 | −23.05 |
| B → P | 3 s | −21.63 | 6.22 | 10.04 | −25.45 |
| B → P | 4 s | 2.11 | 12.68 | 16.04 | −1.25 |
| B → P | 5 s | 57.66 | 12.78 | 20.99 | +49.45 |

At 4 s, P leads B by four joint successes (32 versus 28). Across all deadlines up to that point, P trails by **1.25 ms per input**. At 5 s, P leads by three successes and its integrated advantage reaches **49.45 ms per input**. The integral weights each interval by both its length and the difference in success rates. It does not measure time saved on individual tasks.

## LIBERO Base diagnostic

The [Base replay](../docs/replay.md) compares Joint with Replay (`reuse-ready`) on [2,000 paired starts](../results/base-replay.csv) in different sessions. Here a first displacement of at least 1 mm or first progress toward a task waypoint must occur **by** 100 ms. Clearing the camera view can count as motion without task progress. Native successes changed from 1,905 to 1,906.

| Event | Joint successes | Both timely | Shared gains | Shared losses | Passing entries | Passing exits |
|---|---:|---:|---:|---:|---:|---:|
| Motion | 1,805 → 1,892 | 1,884 | 0 | 0 | 98 | 11 |
| Progress | 1,165 → 1,251 | 1,226 | 0 | 0 | 97 | 11 |

| Event | Joint P95 | Replay P95 | Replay earlier | Median paired difference |
|---|---:|---:|---:|---:|
| Motion | 101.83 ms | 74.72 ms | 431/2,000 | +0.778 ms |
| Progress | 1,521.16 ms | 1,537.88 ms | 443/1,997 | +2.007 ms |

P95 interpolates at zero-based rank 0.95 × (2,000 − 1), treating missing times as positive infinity. Each run lacks progress on the same three inputs. Paired differences use finite observations in both runs and subtract Joint from Replay. The smaller motion P95 coexists with later motion on 1,569 starts. These descriptive comparisons use different clocks and event definitions across suites. They cannot isolate a controller change or establish transfer to unseen tasks.

### Motion and progress within Replay

The `libero_base.replay_100_ms` check compares event sets on the same Replay starts. Of 1,892 successes with motion by 100 ms, 1,251 also met the progress deadline. Among the remaining **641**, **635** included camera clearance (496 with six steps and 139 with twenty). The other six had no clearance steps. The records show co-occurrence, without identifying the cause of the delay.
