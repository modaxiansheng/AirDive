# Paced LIBERO controllers

| Mode | Stages | Behavior |
|---|---|---|
| `pose` | `base200`, `base1800` | Original overlap dispatch plus a bounded open-gripper approach and fresh RGB-D verification. This is the 1,844/2,000 Base controller. |
| `joint` | Both Base stages and `pro800`, `pro7200` | The same policy on both suites, with geometry-based recovery, including drawer operations. |
| `reuse` | Both Base and PRO stages | Experimental. Reuse geometry from the drawer preview once, before any simulation step. Preserve the Joint ranking and timing rules. |
| `ready` | Both Base and PRO stages | Experimental. If the ranker is still pending after visual checks, try the registered skills in order without spending simulation steps on neutral holds. |
| `reuse-ready` | Both Base and PRO stages | Experimental. Combine single-use drawer geometry with the dispatch rule from `ready`. |

The [earlier Base run](base.md) uses the original overlap dispatch alone. Keep each run separate. Controller development used examples from the benchmark. The stages identify input rosters and do not imply that every stage has been evaluated.

## When the preview already found the handle

The controller can preview a drawer skill before committing to a move. Executing the same skill then repeats scene segmentation, handle detection and bowl localization on the same frame. With `--mode reuse`, the controller stores those three intermediate results, makes defensive copies, and consumes a preview at most once. The regular Joint controller still plans the move and checks its preconditions.

The [implementation](../airdive_joint/frame_reuse.py) checks observation identity and a digest covering the instruction, RGB, depth, camera calibration, table height, hand position and gripper opening. The preview expires on the next drawer call or episode exit. A changed observation, a different control thread or a simulation step prevents reuse. Run one simulator per process. The test never consults task numbers to choose a behavior.

### What changed in 15 paired starts

![First motion on each of 15 matched starts, ordered by task and initial state](frame-reuse.svg)

Both conditions ran the frozen Qwen3.5-4B ranker locally on an A800, with software rendering and a paced 20 Hz controller. We used LIBERO Goal tasks 0, 3 and 5, initial states 8 through 12, seed 2026. Each pair started from separate resets. Eight ran Joint first and seven ran reuse first. The service loaded once in 9.05 seconds. The first Joint call was cold. The paired input and trajectory digests matched within all 15 pairs.

| Development sample | Starts | Joint motion P95 | Reuse motion P95 | Paired median change | Moved by 100 ms and succeeded |
|---|---:|---:|---:|---:|---:|
| All | 15 | 165.17 ms | 148.81 ms | −0.63 ms | 5 → 10 |
| Both warm | 14 | 165.24 ms | 148.94 ms | −0.49 ms | 4 → 9 |
| Goal 0 | 5 | 75.87 ms | 74.36 ms | +1.31 ms | 5 → 5 |
| Goal 3 | 5 | 165.88 ms | 54.21 ms | −110.25 ms | 0 → 5 |
| Goal 5 | 5 | 148.75 ms | 150.07 ms | −0.36 ms | 0 → 0 |

Only Goal 3 consumed the preview. Its five starts account for all the additional successes within the first-motion threshold. Both controllers completed 14/15 tasks, failing on Goal 5 initial state 8. Goal 5 retained two neutral holds per episode. The median paired difference in whole-episode time was −0.009 seconds. The sample covers three development tasks, overlaps the evaluation roster and leaves the 2,000-episode Base result unchanged.

First motion uses 1 mm of measured end-effector displacement. P95 uses linear interpolation at zero-based index 0.95 × (n − 1). The paired column takes the median of per-start differences. A negative value favors reuse. The 30 [summary rows](../results/frame-reuse.csv) include timing and fingerprints. They support a summary audit. Replaying physics requires the original simulator, assets and observations.

Run `python scripts/verify_frame_reuse.py --check-svg` to check the table inputs and figure. Use `--write-svg` to rebuild the plot. For a separate run, use the launcher below with `--mode reuse` and a fresh directory. That launcher schedules a benchmark shard, which is larger than this diagnostic.

### Two drawers and a push control

The [paced reuse panel](https://modaxiansheng.github.io/AirDive/paced-reuse.html) uses Long 3, Goal 3 and Goal 5, episodes 8–12. These 15 development starts overlap other evaluations. Keep this panel separate from the earlier Goal 0, 3 and 5 comparison. The two runs used native scoring, a single A800-SXM4-80GB, the same frozen Qwen3.5-4B model, a 20 Hz command limit and one request per episode. Only the reuse condition could consume the geometry preview. All trials recorded first motion and task progress.

| Sample | Solved | Moved within 100 ms and solved | Progressed within 100 ms and solved | First motion P95, ms |
|---|---:|---:|---:|---:|
| All 15 pairs | 14 → 14 | 4 → 9 | 4 → 9 | 162.01 → 151.96 |
| 14 warm pairs | 13 → 13 | 4 → 8 | 4 → 8 | 162.04 → 151.97 |

The table uses linear interpolation, consistent with the full Base table. Nearest-rank P95 for this small panel equals the maximum, 162.45 → 152.10 ms. Same-frame reuse occurred in the ten drawer runs. Thirteen pairs matched on commands and feedback. In two of the five push pairs, the reuse arm held for an additional step despite consuming no geometry. The two versions finished the same 14 starts. Across the 15 starts, median whole-episode time was 12.19 → 12.25 seconds.

The [export](../results/paced-reuse.csv) preserves execution order, hold counts, activation, model, control and elapsed time, plus a SHA-256 digest of each source record. Parse the leading slot number as the pair ID. A is Joint and B enables reuse. Only the first service request was cold. Run `python scripts/paced_reuse.py` to check the export and recompute the displayed statistics.

## One overhead frame for two bowl handlers

In some LIBERO-PRO starts, the first bowl handler declines a large rim. A second handler can then request the same view before the arm moves. The [opt-in controller](../airdive_joint/bowl_reuse.py) keeps the verified view for one additional read. It also reuses a copy of the detected geometry. A change in the sensor, observation, camera, arm state, thread or simulation step invalidates reuse. A new observation is required after motion.

We chose six previously observed starts by historical render count and alternated the order of the two controllers. Both sides start with a fresh native reset, run direct visual control at 20 Hz and use no model or training. A consumes the existing preview once. B enables the additional view and geometry reuse together. A rejected direct route stays in the results.

| Prior renders | Starts | Renders A → B | Median first motion A → B | Median paired saving | Native successes A → B |
|---|---:|---:|---:|---:|---:|
| Two | 4 | 2 → 1 | 409.52 → 253.15 ms | 155.94 ms | 4 → 4 |
| One | 2 | 1 → 1 | 230.47 → 195.88 ms | 34.58 ms | 2 → 2 |

First motion is the first returned end-effector position at least 1 mm from the settled start. Timings include the first invocation. The median paired saving uses the within-start difference. Each pair matched on initial state, RGB-D, language, all overhead pixels and calibration, command bytes, end-effector and gripper feedback, and native termination. See [all 12 records and hashes](../results/bowl-pairs.csv). This small CPU study measures a combined intervention on selected development inputs. It cannot establish an overall PRO score, a tail latency improvement, or an effect of language ranking. The published full runs retain their original controllers.

### Reproduction with the packaged runner

A [second run of the same 12 episodes](../results/bowl-reproduction.csv) matched all 19 non-timing fields per row. All 1,328 steps matched on commands, end-effector and gripper feedback, and termination. Median first motion was **419.52 → 270.58 ms** for the four repeated-render starts and **227.29 → 199.14 ms** for the controls. The rerun checks reproducibility on the same inputs and adds no new starts. In both tables, `elapsed_s` covers environment construction through the control loop. `extra_views` counts additional reads served from the snapshot.

### Run the six pairs

Use the local [PRO simulator and assets](pro.md), with the PRO configuration directory in `LIBERO_CONFIG_PATH`. The recorded software renderer was Mesa llvmpipe with EGL and two renderer threads, Python 3.12.3, CPU PyTorch 2.5.1, robosuite 1.4.1, MuJoCo 3.3.0, NumPy 1.26.4, SciPy 1.11.4 and OpenCV 4.6.0. Use a fresh output directory. The first command prints the twelve scheduled inputs without launching the simulator.

```bash
python -m scripts.bowl_pairs
python -m scripts.bowl_pairs --run runs/bowl-check
python -m pytest -q tests/test_bowl_pairs.py tests/test_bowl_reuse.py
```

The run writes each step to a per-episode JSON file and summaries to `pairs.csv`. Compare the command and feedback hashes within each pair before interpreting timing. Hardware, system load and library versions affect latency.

## When the model is late

Use `--mode ready` with a fresh output directory for a separate experiment. When a unique visual match is unavailable, the controller checks the ranker once at dispatch. It records `ranked` if the reply is ready and `fixed_pending` otherwise. Each skill still checks its own preconditions. A late reply cannot reorder an ongoing action. A rejected action that has already moved the arm still stops dispatch.

`control_end_ms` records the end of the control loop. The launcher waits for the one outstanding response before closing the episode. `post_control_wait_ms` includes this wait and worker cleanup. `full_s` includes both. A broken planner remains an error. A complete reply that arrived too late stays in `shadow_model`. This option does not bound the network request or guarantee lower wall time. The historical Base and PRO results predate this mode.

### The cost of waiting

[Change the deadline](https://modaxiansheng.github.io/AirDive/dispatch.html) or [inspect the 24 runs](../results/first-action-abba.csv). We selected six previously observed LIBERO Goal 5 starts that had incurred waits. On one A800 PCIe each start ran in order A, B, B, A. Neither mode reused preview geometry. Each trial sent one request to frozen Qwen3.5-4B. A waited and used all 12 rankings. B checked once and acted in a fixed order on all 12 pending replies. Both modes collected the full response.

| Measured outcome | Wait | Check once |
|---|---:|---:|
| Native success | 10/12 | 10/12 |
| First motion by 100 ms and eventual success | 0/12 | 10/12 |
| Task progress by 100 ms and eventual success | 0/12 | 10/12 |
| Hold steps across all trials | 37 | 0 |
| Warm first motion, median across starts | 156.13 ms | 77.53 ms |

Motion requires 1 mm of measured displacement. Progress requires getting 1 mm closer to an active waypoint. The first trial took 801.61 ms to move. For warm timing we removed its entire four-run block and averaged the two observations for each mode within each remaining start. All five moved earlier with B. The median within-start changes were −77.51 ms for motion and +0.64 ms for model computation. The median wall-time change was −0.099 s.

Within each block the inputs, first targets and outcomes agreed, while the candidate orders and first task commands differed. Start 8 failed in all four runs. These repeated trials probe waiting on one task. They give no independent estimate of suite-wide success or P95. Running `python scripts/verify_action_abba.py` checks the exported records and recomputes the summaries. Running `python -m scripts.build_dispatch` rebuilds the chart data.

## Combining reuse and immediate dispatch

We reset the simulator again for both controllers on the same 15 development starts. A ran Joint. B ran `--mode reuse-ready`. Both used the same frozen worker. We alternated which controller ran first. First-motion P95 fell from **167.30 to 74.75 ms**. P95 time to advance 1 mm toward a task target fell from 167.31 to 74.76 ms. Both controllers succeeded on the same 14 starts. The full Base result is unchanged.

![First motion for each paired reset with geometry reuse and immediate dispatch](frame-combined.svg)

| Subset | Pairs | A → B first-motion P95 (ms) | A → B moved by 100 ms and succeeded | Median paired change in episode time (ms) |
|---|---:|---:|---:|---:|
| All | 15 | 167.30 → 74.75 | 5 → 14 | −57.61 |
| Both warm | 14 | 167.59 → 73.27 | 4 → 13 | −55.84 |
| A first | 8 | 164.47 → 75.66 | 3 → 7 | −183.88 |
| B first | 7 | 169.60 → 72.00 | 2 → 7 | +14.80 |

B used the preview on five Goal 3 starts and skipped two neutral holds on each of five Goal 5 starts. Both sides sent 15 live model requests. A used five rankings. B dispatched with ten unique visual matches and five fixed orders while the model was pending. All first targets matched. After removing holds, command sequences still differed on all five Goal 5 starts. Episode time changed in opposite directions across the two run orders. We cannot infer a consistent speedup for the whole episode or a benefit from model ranking here.

The [combined rows](../results/frame-combined.csv) and [reuse-only rows](../results/frame-reuse.csv) come from independent runs on overlapping inputs. Each comparison uses its own A timing. Run `python scripts/verify_frame_combined.py --check-svg` to check the input and trajectory fingerprints, recompute the summary, and compare the plot. Use `--json` for the full breakdown or `--write-svg` to rebuild the figure. These summaries omit the raw simulator frames and weights.

### Does the timing result repeat?

We repeated the [same jobs and acquisition order](../results/frame-repeat.csv) on an A800 PCIe with the same frozen Qwen3.5-4B. The two controllers saw matching inputs within each of the 15 pairs. All 15 visual fingerprints differed between hosts. We compare the two modes within each run and count the roster once.

![A800 PCIe repeat with paired first-motion measurements](frame-repeat.svg)

| Subset | Paired starts | Success A → B | First-motion P95 in ms A → B | Moved by 100 ms and succeeded A → B |
|---|---:|---:|---:|---:|
| All | 15 | 14 → 14 | 189.31 → 85.56 | 5 → 14 |
| Both warm | 14 | 13 → 13 | 189.57 → 85.61 | 4 → 13 |

Each mode sent 15 requests. A used five rankings. B used ten unambiguous visual matches and five fixed orders while the model was still busy. The first targets agreed in every pair. Command sequences agreed in ten pairs. The median paired change in full episode time was −74.66 ms.

These measurements cover Goal tasks 0, 3 and 5. The sample is small and combines two changes. It cannot establish a full-suite speedup or isolate the contribution of either change. Run `python scripts/verify_frame_repeat.py --check-svg` to verify the rows and regenerate the statistics. The public data contain summary clocks and fingerprints. The simulator traces stay out of the release.

### Repeat the paired experiment

Use the same local simulator and frozen model setup described below. The first command prints all 30 launches offline. The second runs them in a fresh directory using one worker.

```sh
python -m scripts.joint_libero --paired
python -m scripts.joint_libero --paired --run \
  --device 0 --python /path/to/model-env/bin/python \
  --weights /path/to/Qwen3.5-4B --output runs/paired-goal
```

The launcher alternates AB and BA for Goal 0, 3 and 5 within each initial state from 8 through 12. Each arm has its own reset, a 300-step budget and one new request. The first run uses a cold worker. The remaining 29 reuse that worker. The launcher compares the instruction, settled state, camera input and starting hand position. A mismatch writes an unmatched record and stops. Keep the new timings separate from the published rows. The included tests check the execution order against the CSV.

## Rechecking before a repeat hold

This separate Goal 5 development pilot reuses the five push starts above. Both arms use Joint with drawer reuse disabled. Each arm makes one new online request. The first neutral hold stays unchanged. When all previous steps were neutral and the reply is still pending, B can wait until 25 ms after the last native step started. This leaves half the 50 ms period for command preparation. A keeps its original check. Both arms retain the same 20 Hz limit.

| Both workers warm, states 9–12 | A · original | B · recheck |
| --- | ---: | ---: |
| Native successes | 4/4 | 4/4 |
| Neutral steps, total | 8 | 4 |
| Median first task command | 136.49 ms | 86.68 ms |
| Median first motion | 152.01 ms | 102.11 ms |
| Median task progress | 152.02 ms | 102.11 ms |
| Native success and motion within 100 ms | 0/4 | 0/4 |
| Native success and progress within 100 ms | 0/4 | 0/4 |

The median of paired progress differences (B minus A) was −49.76 ms. All four extra checks found the pending reply. The two arms agreed on the ranking and shared a neutral prefix. Their first motor commands after that prefix differed. This small pilot cannot establish a suite-wide change in latency or success.

State 8 ran first. A started cold, exhausted 300 holds and never issued a task command. It measured 1 mm of drift at 103.48 ms and received its reply after 41.50 s. B started warm and solved the task without using the extra check. Including this pair gives 4/5 versus 5/5, with startup conditions confounded. Blank event times in the [ten records](../results/hold-recheck.csv) indicate missing events. Timely success counts include all runs in the denominator.

Recompute the table, inspect the order, then optionally run a new pilot with the local setup below. The audit checks the published export digest and recomputes summaries. It cannot recover native traces from hashes alone.

~~~sh
python -m scripts.verify_hold_recheck
python -m scripts.joint_libero --hold-pairs
python -m scripts.joint_libero --hold-pairs --run \
  --device 0 --python /path/to/model-env/bin/python \
  --weights /path/to/Qwen3.5-4B --output runs/push-recheck
~~~

## Reproduction

From the source checkout, use the [Base simulator and ranker setup](base.md) with the relevant local LIBERO assets. The ranker needs a separate GPU environment and a local directory named `Qwen3.5-4B`. Each episode sends one live text request to the frozen BF16 model. The worker scores four skill labels. A unique RGB-D match can dispatch while the ranking is pending. Its unused response is recorded as `shadow_model`. The full clock includes waiting for that response. Model startup is logged separately. There is no training or cached prediction path.

```sh
python -m unittest discover -s tests -p test_joint_libero.py
python -m scripts.joint_libero --mode pose --stage base200 --shard 0
python -m scripts.joint_libero --mode joint --stage pro800 --shard 0 --run \
  --device 0 --python /path/to/model-env/bin/python \
  --weights /path/to/Qwen3.5-4B --output runs/joint-pro800-00
```

Without `--run` the command prints the selected jobs and imports no simulator. Use each shard from 0 through 6 once per stage with a fresh output directory. Use an allocated device and a separate process for each invocation. The simulator uses Mesa llvmpipe. Control is paced at up to 20 Hz. Each scored JSON includes the native result, command bytes, gripper feedback and timestamps. Exceptions stop the shard and leave an error record.

First motion measures 1 mm of end-effector displacement. It can include clearing the camera view. For a separate measure of progress toward a task waypoint, call `airdive_joint.physical.read_result(path.read_bytes(), job)` with the corresponding job from `jobs.jsonl`. This excludes holds and view clearing from task progress. Preserve missing observations in coverage counts.

The public launcher packages these policies with common instrumentation and a new code digest. Additional logging, process startup and hardware load can affect timings. Historical measurements refer to the original runs.
