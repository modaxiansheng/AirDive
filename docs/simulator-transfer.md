# Run AirDive on a new Linux host

Start with the full source checkout at the release commit. Keep the executable bit on `experiments/base/rank.sh`. Set all paths below for the **destination** machine. Use separate fresh shells for LIBERO and RoboDojo to avoid mixing Mesa and Isaac libraries. Keep any paths, environment exports and diagnostic logs private until reviewed.

## 1. Separate a source check from a live run

From the repository root with Python 3.10 or newer, run the following without a model, GPU or benchmark installation.

```bash
for suite in base pro dojo; do
  python -B -m scripts.simulator_preflight "$suite" --dry-run || exit 1
done
python -B -m unittest discover -s tests -p test_simulator_preflight.py
```

`plan_only` checks launch files, executable permissions and the two hashed LIBERO schedules. RoboDojo's official inventory requires a local checkout. Normal preflight uses installed third-party code, reads all model shards for digest verification, initializes CUDA in a separate worker and checks the local tokenizer or processor. LIBERO also creates a 384 × 384 EGL context. RoboDojo runs the native inventory script. Use only trusted local installations and assets. The checker does not download models, submit jobs, start Isaac Kit, allocate model parameters or execute any robot episodes.

Exit 1 with `blocked` means at least one check failed. Fix the named items and rerun. Inspect `version_drift` even when `checks_passed` appears. These checks cannot establish the behavior of a patched simulator, available memory during inference, complete scene dependencies or a single scored trial. Run the smoke commands below before committing to a full evaluation.

## 2. Prepare the two Python environments

Use a separate simulator environment per benchmark stack and a dedicated CUDA worker environment. Set `SIM_PYTHON`, `MODEL_PYTHON` and `QWEN_DIR` to absolute paths. Preserve the virtual environment's Python symlink. See the [model catalog](models.md) for file checksums. Both paths here need the complete local Qwen3.5-4B directory at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, including processor, tokenizer, index and both safetensor shards. Resolve any dangling links after transfer. LIBERO requires the final directory name `Qwen3.5-4B`.

```bash
set -eu
export SIM_PYTHON=/opt/envs/sim/bin/python
export MODEL_PYTHON=/opt/envs/worker/bin/python
export QWEN_DIR=/data/models/Qwen3.5-4B
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$SIM_PYTHON" -m pip check
"$MODEL_PYTHON" -m pip check
```

Install the native simulator and [core packages](../pyproject.toml) in the simulator environment. Supply the core packages, a CUDA-enabled Torch and safetensors to the worker. Use a local package mirror or compatible wheelhouse on an isolated machine. The [Base environment record](base.md#rebuild-the-gpu-schedule) specifies Python 3.12.15, Torch 2.13.0+cu130, Transformers 5.10.4, safetensors 0.8.0 and tokenizers 0.22.2 for the recorded worker. The current `.[planner]` extra pins Transformers 5.27.1 with Python 3.11+, a different software build. Preserve that distinction in replication reports. The [RoboDojo visual worker](robodojo.md) uses `.[dojo]` with Transformers 5.10.4 and torchvision. Ensure the driver supports your Torch CUDA build and the assigned GPU supports BF16. An executable temporary directory is required for the RoboDojo worker shim.

## 3. LIBERO Base and PRO with the Joint controller

Both launchers here import `libero.libero` from **LIBERO-PRO** revision `eafdb809426b13153aa1e4c42d6601844217dfec`. The compatibility module provides the PRO import alias. Keep LIBERO-Plus off this import path. The recorded simulator used Python 3.10.22, CPU Torch 2.13.0, robosuite 1.4.0, MuJoCo 3.2.3, NumPy 1.26.4, SciPy 1.15.3, OpenCV 4.11.0.86, PyOpenGL 3.1.10 and Mesa llvmpipe 26.2.4. Use a fresh writable config directory with a relocated `config.yaml`. Update `benchmark_root` to the imported package directory, and `assets`, `bddl_files` and `init_states` to absolute local directories. Include all scene XML, meshes and textures.

```bash
export LIBERO_ROOT=/data/LIBERO-PRO
export LIBERO_CONFIG_PATH=/data/config/libero
export PYTHONPATH="$PWD:$LIBERO_ROOT"
export MESA_ROOT=/opt/mesa
export __EGL_VENDOR_LIBRARY_FILENAMES="$MESA_ROOT/share/glvnd/egl_vendor.d/50_mesa.json"
export LIBGL_DRIVERS_PATH="$MESA_ROOT/lib/dri"
export LD_LIBRARY_PATH="$MESA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
DEVICE=0  # choose the GPU assigned to this worker
for suite in base pro; do
  "$SIM_PYTHON" -B -m scripts.simulator_preflight "$suite" --device "$DEVICE"
done
```

Adjust vendor and driver paths to the installed Mesa layout. The ranker wrapper resets the library path, so use `AIRDIVE_MODEL_LD_LIBRARY_PATH` for worker-only CUDA libraries if needed. The checker resolves 40 Base or 160 PRO task paths, each with a BDDL file and an initial-state file. PRO uses object, swap, task and language variants. For **trusted** assets, append `--trusted-states` to check all 50 starts per task. The PRO loader uses pickle-compatible Torch deserialization that can execute code. Actual simulation also requires trusted assets.

Run one pilot shard per benchmark in a fresh output location. The first command without `--run` only prints the selected jobs.

```bash
for stage in base200 pro800; do
  "$SIM_PYTHON" -m scripts.joint_libero --mode joint --stage "$stage" --shard 0
  "$SIM_PYTHON" -m scripts.joint_libero --mode joint --stage "$stage" --shard 0 \
    --run --device "$DEVICE" --python "$MODEL_PYTHON" --weights "$QWEN_DIR" \
    --output "runs/joint-$stage-00"
done
```

Use all seven shards 0–6 once per stage across `base200`, `base1800`, `pro800` and `pro7200` for 2,000 and 8,000 distinct starts. Preserve `jobs.jsonl`, configuration, startup and episode records including failures. Validate native verdicts with [Joint's reader](joint-libero.md). Keep the older [transfer controller](base.md) and [PRO transfer](pro.md) results separate.

## 4. RoboDojo RGB-D visual planner

In a fresh shell repeat section 2 with the Isaac and visual-worker interpreters. Use an installed RoboDojo checkout with XPolicyLab, the December 2026 assets, X5 robot and cuRobo files, Isaac Lab, OmegaConf and a working headless RTX renderer. The development stack used an adapted Isaac Sim 6.1. Run its native demo first. Expose one GPU to both processes and use a separate writable runtime per worker. Set `AIRDIVE_KIT_EXPERIENCE` to a local Kit experience if needed. This **offline** check requires a material mirror containing `Materials/2023_1/Base`.

```bash
export ROBODOJO_ROOT=/data/RoboDojo
export AIRDIVE_OFFLINE_ASSETS=/data/omniverse
export PYTHONPATH="$PWD:$ROBODOJO_ROOT:$ROBODOJO_ROOT/XPolicyLab"
export CUDA_VISIBLE_DEVICES=0  # use the assigned GPU
"$SIM_PYTHON" -B -m scripts.simulator_preflight dojo
RUN_DIR="$PWD/runs/dojo-first"
mkdir -p "$PWD/runs"
mkdir "$RUN_DIR"
export AIRDIVE_KIT_LOG="$RUN_DIR/kit.log"
"$SIM_PYTHON" -m scripts.robodojo_jobs --root "$ROBODOJO_ROOT" \
  --task general_pickup --seed 0 > "$RUN_DIR/first.jsonl"
"$SIM_PYTHON" -m scripts.dojo_eval --jobs "$RUN_DIR/first.jsonl" \
  --output "$RUN_DIR/first" --mode stream --max-plans 2 \
  --weights "$QWEN_DIR" --model-python "$MODEL_PYTHON" --fail-fast
```

The preflight checks 54 configurations and parses all 6,300 expected layouts across seeds 0, 1 and 2. The launch runs **one** layout. Inspect Kit logs for missing extensions and materials, then verify the native result before [sharding](robodojo.md#parallel-evaluation). A startup receipt alone supplies no verdict. This procedure exercises the RGB-D visual planner. [Fixed-program runs](lean-fixed.md) require a separate pinned PyRUA-RSI checkout, reviewed program hashes and a compatible segmentation provider for 53 mask-dependent programs. Keep these protocols and their scores separate.
