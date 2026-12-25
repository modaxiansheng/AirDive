# AirDive on a new server

Start from a complete Git checkout or the full AirDive-policy.zip archive. Run from its top-level AirDive directory. If your ZIP reader drops executable bits, run `chmod +x experiments/base/rank.sh`. Keep the source and the files under docs/paper together. `AirDive.pdf` is the current paper. The other paper downloads preserve the December 21 release and predate this transfer kit.

| Command | What actually runs | What it tests |
|---|---|---|
| `bash reproduce.sh` | Standard-library readers, schedule generation, archive and checksum checks | Published scores, paired outcomes, 2,293 development records, all 28 Base and PRO shards |
| `bash env/rebuild.sh physics` | Two fresh simulator resets, RGB-D renders and one native hold on each | The benchmark, renderer and adapter on this host |
| `bash env/rebuild.sh cpu` | Three full simulator episodes with the live FP32 Qwen3.5-4B worker | Vision, model responses, dispatch, closed-loop feedback and native verdicts |
| `bash env/rebuild.sh prepare-gpu` | Simulator installation and model download | Inputs for the GPU workflow below. It schedules no episodes. |

To provision from [ModelScope](models.md#modelscope-downloads) first, run `python3 -IBS get_weights.py ranker --download` from the current checkout. The standalone downloader can also be copied beside the frozen release. The CPU launcher verifies and reuses the downloaded files.

## Prepare a clean Linux host

The offline audit needs Bash, GNU coreutils and Python 3.10 or newer. Simulation uses Linux x86_64, CPython 3.12, glibc 2.28 or newer, Mesa EGL and a writable cache. This is the tested software-rendering path. On Ubuntu 24.04 install the following packages if missing. Use an existing uv installation or put it in a dedicated environment.

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri
python3.12 -m venv runtime/bootstrap
runtime/bootstrap/bin/python -m pip install uv==0.14.0
export PATH="$PWD/runtime/bootstrap/bin:$PATH"
bash reproduce.sh
bash env/rebuild.sh physics
bash env/rebuild.sh cpu
```

Provisioning downloads the exact [LIBERO-PRO source](https://github.com/Zxy-MLlab/LIBERO-PRO/tree/eafdb809426b13153aa1e4c42d6601844217dfec), a [pinned set of initial states and task files](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/tree/c86fc3b8293185a6f373677018ff3e37f8391602) and, for cpu or prepare-gpu, [Qwen3.5-4B](models.md). Use trusted sources only. The simulator deserializes Torch initial states. The installer checks the source archive digest and the 160 PRO task and state pairs. Base uses the original files from the source archive. A revised upstream archive will fail verification. Keep a copy of the verified downloads when planning a move.

Allow about 20 GB of disk space including caches for the CPU path and at least 32 GB of available RAM for the FP32 worker. The original checkpoint is about 9.35 GB. The [simulation lock](../env/linux312-sim.lock) and [worker lock](../env/linux312-cpu.lock) pin distribution URLs and SHA-256. Gym, BDDL and EasyDict build from pinned sources. Their build tools, OS packages, Python and drivers remain external. The [additional Python 3.11 profiles](../env/README.md) cover the CUDA workers and core packages.

Set a different cache with a second argument, for example `bash env/rebuild.sh cpu /data/air-cache`. The default is runtime/transfer. Use a new cache per software version. To reuse downloads offline, copy the **lib** and **weights** subdirectories, move the old lib/config/config.yaml aside and rerun provisioning to regenerate it with destination paths. Build virtual environments on the destination. A disconnected host also needs the package and build caches prepared in advance. To rerun without downloads after installation, use the command below with an unused output directory.

```bash
cache="$PWD/runtime/transfer"
"$cache/sim/bin/python" -B -m scripts.live_cpu --assets "$cache/lib" \
    --model-python "$cache/cpu/bin/python" --weights "$cache/weights/Qwen3.5-4B" \
    --output runs/new-diagnostic
python3 -B -m scripts.public_trace runs/new-diagnostic runs/new-comparison
```

A diagnostic may end in a native task failure. The program accepts a valid failure and aborts on a missing model response, invalid observation or incomplete feedback. Compare [the recorded diagnostics](../results/transfer/episodes.csv) and [per-step feedback](../results/transfer/feedback.csv). Base Long task 0 and PRO Goal language task 9 are the first scheduled jobs in shard zero of each pilot. The third job is the first historically ranked Base example in the paired table. It tests a different dispatch path. This selection precludes an unbiased estimate of success. All three records have zero benchmark credit.

| Case | CPU result | Historical result | CPU steps | Historical steps | Used ranking |
|---|---|---|---:|---:|---|
| Base Long 0, state 8 | Success | Success | 291 | 291 | No |
| PRO Goal language 9, state 8 | Success | Success | 110 | 88 | No |
| Base Long 1, state 6 | Failure | Failure | 58 | 20 | Yes |

The CPU diagnostic uses the Joint policy and telemetry with the CPU worker. The benchmark launcher requires a separate live CUDA worker. Different ranker and rendering speeds can change holds, timing and outcomes. The three matching verdicts provide a functional check only.

## Launch the original GPU protocol

Use a dedicated BF16-capable GPU with at least 11 GiB of total memory for the ranker and a compatible CUDA 13 driver. Run the following with the simulator and model directories on the same host. The dojo environment selects the recorded Transformers 5.10.4 worker libraries. Its interpreter differs from the original Python 3.12 worker. Use the [recorded versions](base.md#rebuild-the-gpu-schedule) when comparing timing.

```bash
set -eu
bash env/rebuild.sh prepare-gpu
python3.11 env/create.py dojo --create runtime/gpu-worker
cache="$PWD/runtime/transfer"
export SIM_PYTHON="$cache/sim/bin/python"
export MODEL_PYTHON="$PWD/runtime/gpu-worker/bin/python"
export QWEN_DIR="$cache/weights/Qwen3.5-4B"
export LIBERO_CONFIG_PATH="$cache/lib/config" PYTHONPATH="$PWD:$cache/lib/LIBERO-PRO"
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
AIRDIVE_MESA_DEVICE=$("$SIM_PYTHON" -IB scripts/mesa_device.py)
export AIRDIVE_MESA_DEVICE
for suite in base pro; do
    "$SIM_PYTHON" -B -m scripts.simulator_preflight "$suite" --device 0 --trusted-states
done
"$SIM_PYTHON" -B -m scripts.joint_rerun --run --stage base200 --shard 0 \
    --device 0 --python "$MODEL_PYTHON" --weights "$QWEN_DIR"
"$SIM_PYTHON" -B -m scripts.joint_rerun --stage base200 --shard 0 --audit
```

After this 29-episode shard, remove both selectors from the last two commands to run and audit the 28 shards sequentially. [Resuming and comparing](joint-rerun.md) checks complete shards and keeps interrupted attempts separate. New outcomes stay in runs/joint. Missing outcomes never inherit a historical verdict.

For [RoboDojo](simulator-transfer.md), [fixed PyRUA programs and SAM 3](lean-fixed.md), [Plus, RoboTwin, RoboCasa and pilots](setup.md), obtain the upstream simulators, task assets and model permissions separately. The LIBERO diagnostic does not cover these environments.
