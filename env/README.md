# AirDive environments for Linux x86_64

Use CPython 3.11 with venv and ensurepip, glibc 2.28 or newer, and system OpenGL libraries for OpenCV. Run from a complete AirDive source checkout. A new virtual environment is required for each selected profile. The script never replaces an existing environment.

| Profile | Wheels | Purpose |
| --- | ---: | --- |
| controller | 11 | Core AirDive imports and pytest. No simulator or model runtime. |
| ranker | 65 | Default text worker, Transformers 5.27.1 and Torch 2.13.0 with CUDA 13.0 dependencies. |
| vision | 48 | Qwen2.5-VL, Transformers 4.51.3, Torch 2.8.0 with CUDA 12.8 dependencies and torchvision 0.23.0. |
| dojo | 63 | Qwen3.5 visual worker, Transformers 5.10.4, Torch 2.13.0 and torchvision 0.28.0. This library set also matches the recorded [Base ranker](../docs/base.md) versions for Torch, Transformers, tokenizers and safetensors. |
| base-sim | 29 | CPU Torch 2.13.0, robosuite 1.4.0 and MuJoCo 3.2.3 for the [Base schedule](../docs/base.md). Requires external LIBERO code and assets. |

## Inspect and install

Without `--create`, this checks the lock syntax and prints the wheel count and lock digest offline. Installation downloads the listed wheels directly from PyPI file storage or the PyTorch CPU index, checks SHA-256, installs this checkout in editable mode, runs `pip check` and tests imports. The model profiles require several gigabytes each. The system driver must support the appropriate CUDA runtime.

```bash
python3.11 env/create.py controller
python3.11 env/create.py controller --create ./runtime/venvs/controller
python3.11 env/create.py ranker --create ./runtime/venvs/ranker
python3.11 env/create.py vision --create ./runtime/venvs/vision
python3.11 env/create.py dojo --create ./runtime/venvs/dojo
python3.11 env/create.py base-sim --create ./runtime/venvs/base-sim
```

Run only the profiles you need. Select the corresponding interpreter via `--model-python` in [evaluation commands](../docs/evaluation.md). For `scripts.base_schedule`, the ranker parameter is `--python`. Do not mix these profiles in one environment. The recorded Base simulator and model used Python 3.10 and 3.12 respectively. These 3.11 locks are a portability option. For the recorded Base ranker library set, select the dojo interpreter. Use [model setup](../docs/models.md) to obtain weights separately.

## What was checked

The candidate locks use 105 distinct wheels. Each selected wheel's upstream distribution metadata was checked for compatible Python, Linux tags and declared dependency constraints, including requested extras, for CPython 3.11. The hashes are publisher-provided. Installation verifies downloaded files against them. This metadata audit did not download the wheels, install the environments, check GPU availability, or run a simulator. The local project, Python interpreter, pip bootstrap, operating system, driver, checkpoint files and external simulator code are outside these dependency locks.

The Python package set alone cannot reproduce every benchmark. For the Base schedule, install the LIBERO-PRO checkout named in [Base setup](../docs/base.md) and supply its configuration, scene assets and initial states. Use separate environments for other LIBERO variants that share import names. Follow [simulator setup](../docs/setup.md) for RoboCasa, RoboTwin, Gym ALOHA and dm_control. The [RoboDojo host](../docs/robodojo.md) and [fixed programs](../docs/lean-fixed.md) still need their native runtimes, task files and applicable segmentation provider. The dojo profile installs only the model worker stack.
