# Paced LIBERO controllers

| Mode | Stages | Behavior |
|---|---|---|
| `pose` | `base200`, `base1800` | Original overlap dispatch plus a bounded open-gripper approach and fresh RGB-D verification. This is the 1,844/2,000 Base controller. |
| `joint` | Both Base stages and `pro800`, `pro7200` | The same policy on both suites, with geometry-based recovery, including drawer operations. |

The [earlier Base run](base.md) uses the original overlap dispatch alone. Keep the three runs separate. Controller development used examples from the benchmark. The stages identify input rosters and do not imply that every stage has been evaluated.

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

The public launcher packages both policies with common instrumentation and a new code digest. Additional logging, process startup and hardware load can affect timings. Historical measurements refer to the original runs.
