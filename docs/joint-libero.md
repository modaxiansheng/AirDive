# Paced LIBERO controllers

| Mode | Stages | Behavior |
|---|---|---|
| `pose` | `base200`, `base1800` | Original overlap dispatch plus a bounded open-gripper approach and fresh RGB-D verification. This is the 1,844/2,000 Base controller. |
| `joint` | Both Base stages and `pro800`, `pro7200` | The same policy on both suites, with geometry-based recovery, including drawer operations. |
| `reuse` | Both Base and PRO stages | Experimental. Reuse geometry from the drawer preview once, before any simulation step. Preserve the Joint ranking and timing rules. |
| `ready` | Both Base and PRO stages | Experimental. If the ranker is still pending after visual checks, try the registered skills in order without spending simulation steps on neutral holds. |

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

## When the model is late

Use `--mode ready` with a fresh output directory for a separate experiment. When a unique visual match is unavailable, the controller checks the ranker once at dispatch. It records `ranked` if the reply is ready and `fixed_pending` otherwise. Each skill still checks its own preconditions. A late reply cannot reorder an ongoing action. A rejected action that has already moved the arm still stops dispatch.

`control_end_ms` records the end of the control loop. The launcher waits for the one outstanding response before closing the episode. `post_control_wait_ms` includes this wait and worker cleanup. `full_s` includes both. A broken planner remains an error. A complete reply that arrived too late stays in `shadow_model`. This option does not bound the network request or guarantee lower wall time. The historical Base and PRO results predate this mode.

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
