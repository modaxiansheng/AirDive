# Set up AirDive

Use a source checkout on Linux with Python 3.10 or newer. Run commands from the repository root. Supply the simulator assets, initial states and model files locally. No demonstration trajectories or training jobs are required.

Verify the [pinned models and digests](models.md) before starting the simulators.

For the 2,000-trial LIBERO Base run, use the [separate GPU and simulator environment record](base.md#rebuild-the-gpu-schedule). The earlier evaluation environments follow below.

## Python environments

Use the simulator's Python for evaluation and a separate Python for each GPU model. Keep LIBERO Base and Plus in separate environments because they share an import name.

Install the [core dependencies](../pyproject.toml) into the chosen simulator environment after installing its native stack. Editable installation keeps the source files and manifests available to the evaluators.

```bash
python -m pip install -e .
python -m pip check
```

For GPU inference, install one model extra per environment. The Qwen3.5 ranking worker requires Python 3.11 or newer for [Transformers 5.27.1](https://pypi.org/project/transformers/5.27.1/). The extras pin different Transformers versions.

| Used by | Install in the model environment | Local checkpoint |
| --- | --- | --- |
| LIBERO Base, PRO, 90 | `python -m pip install -e '.[planner]'` | `Qwen3.5-4B` with tokenizer and safetensors |
| RoboTwin, RoboCasa365, robosuite, Gym ALOHA, dm_control | `python -m pip install -e '.[model]'` | `Qwen2.5-VL-3B-Instruct` with processor, tokenizer and safetensors |

Both workers use local files, CUDA, BF16 and PyTorch scaled dot-product attention. The text worker uses Transformers 5.27.1. The vision worker uses Transformers 4.51.3 and was run with PyTorch 2.8.0+cu128. Pass the worker's Python executable with `--model-python` and its checkpoint directory with `--weights`.

## Simulator dependencies

Versions below describe the recorded setup for each simulator.

| Environment | Simulator and resources |
| --- | --- |
| LIBERO Base and LIBERO-90 | `libero.libero` with the requested suites, BDDL files, initial states and scene assets. The GPU setup used robosuite 1.5.2 and MuJoCo 3.3.0. |
| LIBERO-PRO | `liberopro.liberopro` with the matching perturbation directories for both tasks and initial states. The simulator process uses PyTorch to read initial states. |
| LIBERO-Plus | The Plus build of `libero.libero` with extended assets, its image perturbation wrapper, PyOpenGL and Mesa software EGL. See the CPU setup below. |
| RoboCasa365 | RoboCasa 1.0.1, robosuite 1.5.2, MuJoCo 3.3.1 and Gymnasium 0.29.1. Populate the kitchen layouts, styles, fixtures, objects and textures. The Gym adapter uses the task registry for episode limits. |
| robosuite | robosuite 1.5.2 with Panda, the Lift and Stack tasks, offscreen depth rendering and the `OSC_POSE` arm controller. |
| Gym ALOHA | `gym_aloha` 0.1.5, Gymnasium 1.4.0 and MuJoCo 3.3.0. Include the package's two-arm XML and mesh assets and its dm_control dependency. |
| dm_control | The `dm_control.manipulation` Jaco tasks with MuJoCo, the `front_close` camera and depth rendering. |
| RoboTwin | RoboTwin 2.0, SAPIEN, cuRobo, Vulkan and the ALOHA-AgileX assets. Set `ROBOTWIN_ROOT` to the simulator checkout and [generate the task lists](robotwin.md). |

### RoboDojo

Follow the [RoboDojo guide](robodojo.md) for the separate Qwen3.5 visual environment, native simulator setup and sharded launcher.

### LIBERO paths

Set `LIBERO_CONFIG_PATH` to a writable directory containing the appropriate `config.yaml` for each variant. Its `bddl_files` and `init_states` entries must point to the directories containing the suite subdirectories. Keep scene assets where that simulator package expects them. Use trusted initial states only. The [PRO loader](../airdive/adapters/libero.py) deserializes NumPy arrays with `torch.load(..., weights_only=False)`.

### GPU and rendering

Select one GPU for the model worker with `--device` or `AIRDIVE_DEVICE`. The [launcher](../scripts/eval.py) selects EGL for MuJoCo. On multi-GPU hosts, set `MUJOCO_EGL_DEVICE_ID` using the host's EGL enumeration. CUDA and EGL indices can differ. RoboTwin uses Vulkan.

### LIBERO-Plus on CPU

Run `plus56` with the Plus simulator's Python and a single Mesa software EGL device. Pass a local llama.cpp executable with `--llama-server` and `Qwen3VL-4B-Instruct-Q4_K_M.gguf` with `--weights`. The launcher passes these paths to the [CPU runner](../scripts/plus_local.py) as `AIRDIVE_LLAMA_SERVER` and `AIRDIVE_GGUF`. The runner starts a loopback server with GPU offload and the vision projector disabled. Use a build that exposes token probabilities and prompt-cache counts through `/completion`.

Continue to [Evaluation](evaluation.md) for the suite commands or [Architecture](architecture.md) for the observation and timing conventions.
