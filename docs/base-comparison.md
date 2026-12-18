# LIBERO Base on 2,000 matched inputs

[Compare the runs](https://modaxiansheng.github.io/AirDive/#base-compare) · [Paired CSV](../results/base-paired.csv) · [Summary script](../scripts/base_pairs.py) · [Controllers](joint-libero.md)

Each controller ran on the same 40 tasks, with 50 initial states per task and seed 2026. The 200 pilot inputs (states 8–12) are included once. Pairing checked instructions, settled state and step budget. The original archive lacks the complete camera and motor traces needed for a byte-level comparison across all three runs. Development included benchmark examples.

| Run | Native successes | First-motion P95 | No motion | Progress P95 | No progress |
|---|---:|---:|---:|---:|---:|
| Original | 1,843 (92.15%) | 408.07 ms | 17 | Unrecorded | Unrecorded |
| Pose | 1,844 (92.20%) | 73.36 ms | 1 | 1,301.73 ms | 10 |
| Joint | 1,905 (95.25%) | 101.83 ms | 0 | 1,520.19 ms | 3 |

The original controller overlaps a frozen text model request with geometry checks. Pose adds an early approach with visual verification. Joint includes additional skill and recovery changes. Every trial requested a ranking. The controllers used it to select a skill in 70, 53 and 53 trials respectively. Differences between runs combine several changes.

## Reading the curves

At each deadline, the numerator counts trials that reached the selected event by that time and eventually succeeded. The denominator includes every selected input. A motion deadline of 100 ms allows the task to finish later. P95 uses linear interpolation over recorded events, including those in failed trials. Each timing tab starts with its own deadline. Select a suite to filter the curves and the adjoining table. The task changes below them always cover the full set.

* **First motion** measures a 1 mm displacement of the end effector from its settled position. It can include drift during a hold or a move to clear the camera.
* **Task progress** requires moving 1 mm closer to an active task waypoint after excluding holds and view clearing. This does not verify object movement. The original run lacks this measurement.
* **Full episode** includes reset and waiting for the model response, including a response unused for dispatch.
* **With startup** adds model startup to the first trial in each process. Each run had seven pilot and seven extension processes. The Pose pilot ran on a development machine and the extension ran on a cluster. Runs were separate, so host load can influence timing.

| Run | Motion by 100 ms and success | Progress by 100 ms and success | Full episode within 20 s and success | With startup within 20 s and success |
|---|---:|---:|---:|---:|
| Original | 1,624 | Unrecorded | 1,836 | 1,830 |
| Pose | 1,803 | 1,168 | 1,838 | 1,833 |
| Joint | 1,805 | 1,165 | 1,904 | 1,893 |

The control clock also records the final successful feedback in Pose and Joint. All 1,844 and 1,905 successes respectively reached that point within 20 seconds of control start. The two full-episode columns include additional time.

## Changes from Original to Joint

The 65 gains and three losses gave a net increase of 62 successes. Three tasks accounted for this increase. Task and initial-state indices start at zero.

| Task | Original | Pose | Joint | Gains | Losses |
|---|---:|---:|---:|---:|---:|
| Long 03 | 20 | 20 | 50 | 30 | 0 |
| Long 09 | 15 | 17 | 37 | 22 | 0 |
| Goal 05 | 39 | 38 | 49 | 11 | 1 |
| Object 01 | 47 | 47 | 47 | 1 | 1 |
| Object 07 | 49 | 49 | 49 | 1 | 1 |

The losses occurred on Object 01 state 05, Object 07 state 22 and Goal 05 state 18. Each Object task also had one gain. The other 35 tasks had identical outcomes for these two runs. This concentration limits what the aggregate improvement says about other tasks.

## Offline checks

From the checkout root, run the following commands with Python 3.10 or later. The data module preserves the timing precision of the CSV, uses no network requests and works when opening `docs/index.html` directly.

```sh
python -m scripts.base_pairs results/base-paired.csv
python -m scripts.base_pair_site --check
python -m unittest discover -s tests -p test_base_pair_site.py
```

Regenerate the local data module with `python -m scripts.base_pair_site`. The CSV contains one row per matched input. A blank event in a measured column means that event was absent. Original progress columns are omitted. The scripts check the public table and recompute the summaries without rerunning the simulator.
