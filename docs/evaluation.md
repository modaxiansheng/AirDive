# Run an evaluation

From the repository root, use Python 3.10 or newer. These commands only need
the standard library. A preview prints the command with placeholders for
missing paths and skips checks for installed models and simulators.

```sh
python -m scripts.eval --list
python -m scripts.eval base40 --dry-run
python -m scripts.eval casa-feedback --seed 9 --dry-run
```

## Local setup

Install the chosen simulator with its assets and configure rendering before
running a batch. MuJoCo uses EGL. Set `MUJOCO_EGL_DEVICE_ID` to the appropriate
EGL index if needed. RoboTwin uses SAPIEN and Vulkan. Keep LIBERO and
LIBERO-Plus in separate environments because both import as `libero`.

Run the launcher from the simulator environment or pass `--sim-python`.
For GPU batches, set `AIRDIVE_DEVICE` to a single GPU selector or pass
`--device`. The launcher also accepts a single `CUDA_VISIBLE_DEVICES` value.
Set `WEIGHTS` to the local checkpoint directory for the selected model and
`MODEL_PYTHON` to the Python executable in its inference environment.
Workers load local weights with Hugging Face offline mode enabled.

```sh
python -m scripts.eval base40 --output runs/base40 \
  --weights "$WEIGHTS" --model-python "$MODEL_PYTHON"
```

Use a separate output directory for each batch and seed. The evaluators save
the job list, startup information and individual JSON records. Check for missing
jobs and records containing `error` even if the process exits successfully.

## Batches

| Names | Episodes per batch | Protocol |
| --- | --- | --- |
| `base40`, `base-second` | 40, 40 | LIBERO Base with initial states 0 and 1 |
| `pro80`, `pro-rest` | 80, 80 | Complementary LIBERO-PRO task lists |
| `long10`, `long-rest` | 10, 80 | LIBERO-90 with a 520-step limit |
| `table32`, `twin-a`, `twin-b` | 32, 34, 34 | RoboTwin clean tasks, seeds 0 and 1, two plans at most |
| `casa-transfer`, `casa-target` | 8, 46 | RoboCasa365 target split, seed 7, one plan |
| `casa-feedback` | 3 per seed | Separate kitchen control policy with `--seed 7`, `8` or `9` |
| `robosuite` | 6 | Panda Lift and Stack, seeds 7, 8 and 9 |
| `aloha` | 2 | Gym ALOHA TransferCube and Insertion |
| `dm-control` | 3 | Jaco vision tasks with continuous rewards |
| `plus56` | 56 | LIBERO-Plus with seven perturbation types |

Base, PRO and LIBERO-90 use Qwen3.5-4B to rank skills and target 20 Hz
control. The other GPU batches use Qwen2.5-VL-3B-Instruct. Four of the
eight `casa-transfer` tasks belong to Target50. Combine just those four with
the 46 `casa-target` tasks when reporting Target50.

For RoboTwin, set `ROBOTWIN_ROOT` to the [local checkout](robotwin.md) and
generate the task lists before the first run.

```sh
python -m scripts.robotwin_roster --root "$ROBOTWIN_ROOT" --output configs/smoke
python -m scripts.eval table32 --output runs/table32 \
  --weights "$WEIGHTS" --model-python "$MODEL_PYTHON"
```

## CPU evaluation for LIBERO-Plus

Use a Mesa software EGL environment with LIBERO-Plus installed. Set `GGUF`
to the local `Qwen3VL-4B-Instruct-Q4_K_M.gguf` file and `LLAMA_SERVER` to
the local `llama-server` executable. The controller ranks skills from text.
The server accepts loopback requests only and shuts down after the batch.

```sh
python -m scripts.eval plus56 --output runs/plus56 \
  --weights "$GGUF" --llama-server "$LLAMA_SERVER"
```
