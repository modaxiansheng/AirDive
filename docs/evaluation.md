# Run an evaluation

From the repository root, use Python 3.10 or newer. Listing, previewing and
checking runs only need the standard library. A preview prints the worker
command with placeholders for missing paths. It skips checks for installed
models and simulators and leaves the output directory untouched. Launch
through `scripts.eval` to keep the directory checks and lock enabled.

```sh
python -m scripts.eval --list
python -m scripts.eval base40 --dry-run
python -m scripts.eval casa-feedback --seed 9 --dry-run
```

For the [2,000-trial LIBERO Base run and its 200 matched controls](base.md), use `python -m scripts.base_report`. The 80-trial Base sample in the original ledger uses a different protocol.

## Local setup

Install the chosen simulator with its assets on Linux and configure rendering
before running a batch. MuJoCo uses EGL. Select the renderer with
`--egl-device` or `MUJOCO_EGL_DEVICE_ID`. On multi-GPU hosts, verify the EGL
index for the intended GPU. CUDA and EGL can use different device numbers.
Omitting both settings leaves renderer selection to the simulator.
RoboTwin uses SAPIEN and Vulkan. Keep LIBERO and
LIBERO-Plus in separate environments because both import as `libero`.

Run the launcher from the simulator environment or pass `--sim-python`.
For GPU batches, pass `--device` or set `AIRDIVE_DEVICE` to a single CUDA
index or GPU UUID. The launcher uses PCI bus ordering and falls back to a
single `CUDA_VISIBLE_DEVICES` value. Choose only an allocated device.
Set `WEIGHTS` to the local checkpoint directory for the selected model and
`MODEL_PYTHON` to the Python executable in its inference environment.
Workers load local weights with Hugging Face offline mode enabled.

```sh
python -m scripts.eval base40 --output runs/base40 \
  --weights "$WEIGHTS" --model-python "$MODEL_PYTHON"
```

## Inspect and resume a run

Use a new or empty output directory for each batch, device and seed.
Inspect an existing directory at any time without starting a model or
simulator. The check reads the saved job list and individual JSON records.

```sh
python -m scripts.eval --check-run runs/base40
```

The JSON summary covers one run and its recorded device. It lists completed
trials, missing IDs, runtime errors, invalid traces and unexpected files.
The checker verifies job identity, step coverage and timing. It checks the
1 mm threshold where displacement is recorded, and matches RoboTwin motion
to the measured physics tick. For traces without displacement samples,
including LIBERO, it checks the recorded timestamp against the commanded
interval. This check cannot reconstruct unrecorded poses.

The success percentage uses the native boolean success flag across all
scheduled trials. For dm_control the checker verifies the reward sequence
and reports the average of the episode means. Both metrics require a
complete run. A completed failure with no motion stays in the denominator.
`first_motion_p95_ms` uses linear interpolation over the `with_motion`
completed trials, including failures. It is provisional during a run and
null when no motion has been observed. `no_motion` counts completed trials
with an explicit null timestamp. A missing field makes the record invalid.

The checker exits with 0 for a complete run, 1 for outstanding or invalid
trials, and 2 for invalid arguments or an unreadable manifest. After the
worker exits successfully, the launcher runs this check automatically.
Worker failures propagate their original exit code.

To continue an interrupted run, repeat its launch command with `--resume`.

```sh
python -m scripts.eval base40 --output runs/base40 --resume \
  --weights "$WEIGHTS" --model-python "$MODEL_PYTHON"
```

The launcher holds an advisory directory lock during execution. Keep the
original device, job list, seed, model and code. The evaluator checks its
saved configuration before writing. The launcher refuses malformed records,
unexpected JSON files and unfinished temporary writes. Inspect these before
choosing a new directory. Completed trials, including failed attempts at
the task, stay in place. LIBERO, RoboTwin and robosuite retry runtime errors
after the launcher copies those records into a `prior-*` subdirectory.
RoboCasa365, Gym ALOHA and dm_control require a fresh directory if runtime
errors exist. All evaluators can continue missing trials.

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

## CPU runs for LIBERO-PRO and RoboCasa365

`--cpu-tail` selects the same jobs in the same order as the end of a full
batch. It always selects these fixed subsets, independent of previous runs.
The default 16 batches still use their full lists.

| Batch | Full list | CPU subset, counting from 1 | Local checkpoint |
| --- | ---: | ---: | --- |
| `pro-rest` | 80 | 19–80 (62 jobs) | Qwen3.5-4B |
| `casa-target` | 46 | 43–46 (4 jobs) | Qwen2.5-VL-3B-Instruct |

```sh
python -m scripts.eval --list --cpu-tail
python -m scripts.eval pro-rest --cpu-tail --dry-run
python -m scripts.eval casa-target --cpu-tail --dry-run
```

Install Mesa software EGL in each simulator environment. The launcher
hides CUDA and uses one Mesa thread. Each frozen model runs in float32
with four CPU threads. If needed, set `__EGL_VENDOR_LIBRARY_FILENAMES`
to the local Mesa vendor JSON. The simulator verifies software rendering
at startup. Omit `--device` and `--egl-device`.

Run each command in its corresponding simulator environment. Use the
local weights and model interpreter for that checkpoint. PRO also needs
the usual LIBERO-PRO asset configuration.

```sh
python -m scripts.eval pro-rest --cpu-tail --output runs/pro-cpu62 \
  --weights "$PRO_WEIGHTS" --model-python "$PRO_MODEL_PYTHON"
python -m scripts.eval casa-target --cpu-tail --output runs/casa-cpu4 \
  --weights "$CASA_WEIGHTS" --model-python "$CASA_MODEL_PYTHON"
python -m scripts.eval --check-run runs/pro-cpu62
python -m scripts.eval --check-run runs/casa-cpu4
```

Keep CPU and GPU outputs in separate directories. To resume a CPU run,
repeat its launch command with both `--cpu-tail` and `--resume`. The
directory lock and inspection rules above apply. Count each job once
when combining coverage. Report latency by device.

## CPU evaluation for LIBERO-Plus

Use a Mesa software EGL environment with LIBERO-Plus installed. Set `GGUF`
to the local `Qwen3VL-4B-Instruct-Q4_K_M.gguf` file and `LLAMA_SERVER` to
the local `llama-server` executable. The controller ranks skills from text.
The server accepts loopback requests only and shuts down after the batch.

```sh
python -m scripts.eval plus56 --output runs/plus56 \
  --weights "$GGUF" --llama-server "$LLAMA_SERVER"
```

## LIBERO-Plus grid

The [280-job roster](../configs/smoke/plus280.jsonl) selects one public instance per original task and perturbation type. All 40 original tasks have seven perturbations. The draw used the selection seed `20261218-280` and excluded the 168 previously scheduled instances. Every job uses episode 0 and environment seed 0. This is a stratified sample of the 10,030 instances. It runs one simulator, two Mesa threads and one local three-thread text ranker. The launcher checks the roster digest before inference.

```sh
python -m scripts.eval plus280 --output runs/plus280 \
  --weights "$GGUF" --llama-server "$LLAMA_SERVER"
python -m scripts.eval --check-run runs/plus280
```

[Inspect every trial](https://modaxiansheng.github.io/AirDive/#plus-grid) or run `python -m scripts.plus_report` with Python 3.10 or later. This checks the [trial table](../results/plus-280.csv), roster digest, trial IDs, time ranges, task coverage and chart. The launcher uses the same roster as the measured run. The published code includes portability changes. Results come from the original experiment.

| Change | Native successes | No segment | No measured motion | First motion P95 | Started within 100 ms and succeeded |
|---|---:|---:|---:|---:|---:|
| Language | 21/40 | 16 | 15 | 231.65 ms | 10 |
| Layout | 24/40 | 1 | 1 | 214.04 ms | 11 |
| Sensor noise | 24/40 | 7 | 6 | 1,283.81 ms | 3 |
| Lighting | 30/40 | 3 | 2 | 488.77 ms | 1 |
| Viewpoint | 31/40 | 3 | 3 | 252.25 ms | 14 |
| Robot pose | 32/40 | 2 | 0 | 243.56 ms | 15 |
| Background | 35/40 | 1 | 1 | 243.13 ms | 17 |
| **All** | **197/280** | **33** | **28** | **514.62 ms** | **71** |

Each trial used a single 256 × 256 perturbed RGB-D camera, 10 settling steps and the suite's native step limit. A local [Qwen3-VL-4B text ranker](models.md) answered one request per trial with prompt caching disabled. The controller tried ranked skills until one accepted or execution stopped. A skill can reject a request even after a preliminary approach. The table records both the first ranked skill and the selected skill. The ranker only saw text.

- `base_task` indexes the original task within its suite. `task` indexes the perturbed instance. Both are zero-based. The original task and category are analysis labels, unavailable to skill selection.
- `success` is the environment result. The outcomes are success (197), no matching skill (48), a stalled motion (9) and execution ending without the goal predicate (26). No failures were dropped.
- `first_motion_ms` is the first returned end-effector position at least 1 mm from the initial position. The clock starts after reset and before ranking. Five trials crossed the threshold during holds alone. Missing motion times are blank and excluded from the percentile. All trials count toward the 100 ms success metric.
- `first_segment_ms` timestamps a commanded segment. `first_nonclearing_ms` excludes the camera-clearing segment. Neither measures displacement. `holds` counts neutral steps against the native budget. Commands were paced at up to 20 Hz.
- `request_ms` covers the request and reply. `model_ready_ms` measures from the policy clock origin. `episode_s` includes environment setup and reset, excludes model loading and has a median of 16.26 s. Shared CPU load affects these timings.
- Digests identify the original settled state, instruction and source record. Original simulator assets, prompts from the benchmark and machine paths stay outside this table. The chart rounds timing fields for display.

The 280 instances are disjoint from the earlier scheduled instances. The underlying task families recur across runs. This sample cannot estimate performance on unseen tasks or establish the result on all 10,030 instances.

## Paired LIBERO execution

Use the [experimental CPU dispatcher](../scripts/libero_overlap.py) to compare two policies with the same initial states and model. Both request a local Qwen3.5-4B ranking. The wait condition can start a high approach while it waits for scores. The overlap condition can proceed with a single language-matched skill when RGB-D supports its open-hand approach. The simulator runs at up to 20 Hz and charges neutral waiting steps to the native budget.

From the Base simulator environment, set `QWEN35_DIR` and `PLANNER_PYTHON` to the [local checkpoint and model interpreter](models.md). Use a software EGL device. Keep one writer per output directory.

```sh
mkdir -p runs
export AIRDIVE_DEVICE=cpu CUDA_VISIBLE_DEVICES='' LIBGL_ALWAYS_SOFTWARE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.libero_inventory base --episodes 5 6 7 > runs/base120.jsonl
for mode in wait overlap
do
  python -m scripts.libero_overlap --registry steady --dispatch "$mode" \
    --mesa --paced --jobs runs/base120.jsonl --output "runs/base120-$mode" \
    --python "$PLANNER_PYTHON" --weights "$QWEN35_DIR"
done
```

For the four-axis PRO sample, switch to the PRO simulator environment and generate the job list with `python -m scripts.libero_inventory pro --episodes 1 > runs/pro160.jsonl`. Repeat the loop with `--registry transfer`, `--jobs runs/pro160.jsonl` and `--output "runs/pro160-$mode"`.

Pair by job ID and verify the initial state and instruction digests. A `unique_rgbd_rule` decision uses the geometric skill. Its model response is logged as `shadow_model`. A `ranked` decision uses model scores. A `no_dispatch` trial remains in the denominator. Compare first motion, decision time, policy time including the pending reply and native success separately. A 1 mm movement can come from clearing the camera.

### Inspect the paired pilot

The [pilot data](../results/paired-timing.json) contain the 24 paired jobs used in the [interactive timeline](https://modaxiansheng.github.io/AirDive/#timing). Each record contains the job and two sets of observed timings. Only pairs with matching initial-state and instruction digests are included. The CPU experiment used Qwen3.5-4B in FP32, Mesa rendering, an optional calibrated overhead view and a control loop paced at up to 20 Hz.

All time fields use milliseconds from policy entry. `motion` records the first 1 mm of displacement. `decision` marks skill selection, `reply` the ranker return, `end` the end of control and `time` the overall policy duration including any pending reply. The step budget includes `hold` steps. A `direct` decision uses geometric checks and a `ranked` decision uses the model scores. Trial outcomes use native simulator success.

Run `python -m scripts.site_data --check` to verify that the project page matches these records and the [episode table](../results/episodes.csv). To preview the page offline, open [index.html](index.html) with its sibling assets in the same folder. The animated arm is a kinematic illustration. The two timelines and trial explorer use measured records.
