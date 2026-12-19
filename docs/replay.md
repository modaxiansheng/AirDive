# When does the robot start working on the task?

[Inspect each start](https://modaxiansheng.github.io/AirDive/replay.html) · [4,000 trial records](../results/base-replay.csv) · [Recompute results](../scripts/check_base_replay.py)

A robot can move to clear the camera view before it reaches toward an object. On all 2,000 LIBERO Base starts, the updated controller moved sooner at the 95th percentile. Its first movement toward a task waypoint took slightly longer at the same percentile.

| Measure | Joint | Replay |
|---|---:|---:|
| Native successes | 1,905 / 2,000 | 1,906 / 2,000 |
| First motion P95 | 101.83 ms | 74.72 ms |
| First task command P95 | 1,444.60 ms | 1,461.18 ms |
| First task progress P95 | 1,521.16 ms | 1,537.88 ms |
| Full episode P95 | 18.08 s | 18.22 s |
| Motion by 100 ms and eventual success | 1,805 | 1,892 |
| Progress by 100 ms and eventual success | 1,165 | 1,251 |
| No motion / no progress | 0 / 3 | 0 / 3 |
| Rankings requested / used | 2,000 / 53 | 2,000 / 4 |
| First requests per process | 14 | 10 |

Joint and Replay used different sessions. They shared the same 40 tasks, 50 starts per task, seed 2026, calibrated 384-pixel observations, 20 Hz control rate and frozen Qwen3.5-4B ranker. We checked initial state, visual input and language for each pair. All starts had prior runs. Episodes 13–17 also appear in the [200-pair interleaved study](motion.md). The two studies overlap and give no estimate of performance on unseen tasks.

## What happened during the wait?

Replay uses the public controller mode `reuse-ready`. It can reuse a drawer geometry estimate on the same observation. If the ranking is still pending when a choice is needed, the controller begins in the preset skill order. This happened 49 times. The selected skill agreed across every pair, and 1,950 pairs had identical action bytes. On Goal 5, start 18, Joint waited two steps and failed after 141 steps. Replay used the same skill without waiting and succeeded after 196 steps. This was the only outcome change. The comparison does not isolate the effect of model ranking, caching or waiting.

At a 100 ms deadline, 98 starts gained a timely motion and eventual success. Eleven lost it. The margin was much smaller for full-episode success. All 147 measured progress events taking longer than one second in Replay came from Long tasks 0, 1 and 7. In each case the controller used 20 steps to clear the view. A separate three starts never issued a task command.

| Replay group | Starts | First-motion P95 | Full-episode P95 |
|---|---:|---:|---:|
| First request | 10 | 89.18 ms | 58.96 s |
| Later requests | 1,990 | 74.70 ms | 18.18 s |

Each process loads the model once before the first trial. Cold refers to the first request in that process. Full episode time includes the reset and any wait for an outstanding model response. The interactive warm filter keeps a pair only if both requests were warm.

## Read the data

`motion_ms` measures the first observed displacement of at least 1 mm. `command_ms` and `progress_ms` measure the first task command and the first observed progress toward a task waypoint. Holds and camera clearance cannot satisfy task progress. Times are relative to policy start. An event must occur by the selected deadline, and native success can come later. Missing events never qualify. We sort missing times last for all-start P95 and interpolate at 0.95 × (N − 1). P95 over the 1,997 observed progress times alone was 1,520.19 ms for Joint and 1,537.21 ms for Replay.

The CSV stores one row per trial, with the older Joint row first in each pair. `input_sha` is a digest of the job and the three verified input digests. `native_sha` hashes the ordered control action bytes, including holds and view clearing. The success column comes directly from the simulator. Session number, position and the count of initial view-clearing steps are provided for Replay. A blank clearing count there means no task command. Task and start indices begin at zero.

## Reproduce

The standard library is enough to verify the table and its website export.

```bash
python -m scripts.check_base_replay
python -m scripts.replay_sessions --session 0
```

The second command prints 200 jobs. Session indices 0–9 reproduce the recorded input order across ten processes. For execution, follow the [Base environment setup](base.md) and supply an assigned GPU, local model and fresh output directory. Launch each session in its own process.

```bash
python -m scripts.replay_sessions --session 0 --run --device 0 \
  --python "$PLANNER_PYTHON" --weights "$QWEN35_DIR" --output runs/replay-00
```

The public runner records the dispatch readiness result and its time. The original recorder also kept internal timings for the readiness check. The inputs and decision rule are fixed, but hardware, system load, recording and model readiness can change the measured times and actions.
