# RoboDojo with a frozen visual planner

This is an experimental RGB-D evaluation path for the dual-X5 simulator. It uses a head camera, depth, camera calibration, arm state and the task instruction. It drives native joint actions and reads the task's final success and score. Extra depth and calibration change the observation protocol. Keep these experiments separate from RGB-only leaderboards and from the fixed results in this repository.

## Local requirements

Use an existing RoboDojo installation with the evaluation layouts, X5 assets, Isaac Lab, cuRobo and a working headless renderer. The development run used a locally adapted Isaac Sim 6.1 installation, the December 2026 asset set and a single visible BF16 GPU. Stock simulator compatibility depends on the installed checkout. Check the native demo in that environment first.

Use a separate Python environment with a local Qwen3.5-4B checkpoint, its processor, safetensors, PyTorch and Transformers. The tested worker used PyTorch 2.13.0+cu130 and Transformers 5.10.4. Both environments need the AirDive core dependencies. The worker uses local files only and disables gradients. Its 10 GiB PyTorch allocator limit excludes the simulator and driver allocations.

From the AirDive checkout, set `SIM_PYTHON`, `MODEL_PYTHON`, `ROBODOJO_ROOT`, `QWEN_DIR` and `RUN_DIR` to absolute paths. Use a worker with one visible GPU and a writable, executable temporary directory. Keep the renderer and the model on the same assigned device. Use an isolated checkout or writable runtime directory for each simulation worker.

```bash
mkdir -p "$RUN_DIR"
export PYTHONPATH="$PWD:$ROBODOJO_ROOT:$ROBODOJO_ROOT/XPolicyLab"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export AIRDIVE_KIT_LOG="$RUN_DIR/kit.log"
"$SIM_PYTHON" -m scripts.robodojo_jobs --root "$ROBODOJO_ROOT" \
    --task general_pickup --seed 0 > "$RUN_DIR/first.jsonl"
"$SIM_PYTHON" -m scripts.dojo_eval --jobs "$RUN_DIR/first.jsonl" \
    --output "$RUN_DIR/first" --mode stream --max-plans 2 \
    --weights "$QWEN_DIR" --model-python "$MODEL_PYTHON" --fail-fast
```

Set `AIRDIVE_KIT_EXPERIENCE` if the launcher requires an explicit headless rendering experience. For offline rendering, set `AIRDIVE_OFFLINE_ASSETS` to an existing local mirror of the Omniverse content hierarchy, including the required materials and textures under `Materials/2023_1/Base`. Inspect the Kit log for missing dependencies. No model weights, simulator assets, layouts or demonstrations are distributed here.

## Unordered block stacking

[Review the six development layouts](stack-recovery.md) and run the optional contact checks for the remaining block after a handoff. The feedback entry point keeps its original behavior.

## Parallel evaluation

```bash
"$SIM_PYTHON" -m scripts.dojo_shards --root "$ROBODOJO_ROOT" \
    --shards 8 --output "$RUN_DIR/plan"
```

This writes a new directory with eight JSONL files and a manifest. No GPU jobs are submitted. The default inventory has 54 runnable configurations at 25 or 50 layouts each, repeated for seeds 0, 1 and 2. The generator checks 6,300 unique job IDs, records the digest of each shard and balances the sum of native step limits. The simulator verifies individual layouts at reset.

Assign one shard per worker with a distinct output directory and Kit log. Use the same command as above with `--jobs "$RUN_DIR/plan/shard-000.jsonl"` and `--output "$RUN_DIR/shard-000"` for worker zero. Resume by repeating the command with the same settings. Existing records are skipped. Preserve error records when diagnosing runtime issues. A simulator error has no native verdict.

## Timing

Read `startup.json` separately for model loading. Each trial records reset time, policy time, the native step budget and the first measured displacement of at least 1 mm after the observation. The first request can include substantial kernel compilation. Report cold and warm timings separately, include coverage of trials without motion and keep the hardware and observation protocol fixed. A successful smoke test alone does not establish a suite score.

## Experimental feedback controllers

The default command remains `python -m scripts.dojo_eval`. To test changes, keep the same job list, settings and model, change the module name and choose a **new** output directory. Compare all episodes by task, seed and layout. Never overwrite a result when switching controllers.

- `scripts.dojo_adaptive` removes trailing motion qualifiers from object descriptions and resolves ordered color stacks. For three visible blocks it can infer the next transfer from the calibrated depth map and top faces. It checks the observed stack height before the next placement. These local decisions are labeled `rgbd-components`, with zero generated tokens. Other observations go to the frozen visual planner. The grasp controller excludes likely finger surfaces and checks narrow sections of long objects.
- `scripts.dojo_reach` adds a wrist-orientation fallback. When the native inverse-kinematics solver cannot reach the next downward pose, the controller tests up to four bounded tilts toward the target. It submits exactly one native action per step. The trial includes proposal and recovery counts. All solve time is part of policy time.

- `scripts.dojo_feedback` combines the reach fallback with fresh-view grasp retries, contextual colour matching, block staging between arms and RGB-D proposals for buttons, slots and alignment. Its event log records local actions. Use the same input list with a separate output directory.

```sh
"$SIM_PYTHON" -m scripts.dojo_feedback --jobs "$RUN_DIR/first.jsonl" \
    --output "$RUN_DIR/feedback" --mode stream --max-plans 4 \
    --weights "$QWEN_DIR" --model-python "$MODEL_PYTHON" --fail-fast
```

Match the number of planning attempts across controllers when comparing results.

The feedback paths use hand-designed skills. Keep development cases separate from held-out evaluation. A fast geometric decision is not a model response. Motion timing covers active policy actions, with return-to-home steps recorded separately. The adaptive scripts record their own fingerprints in addition to the base evaluator's schedule. Preserve the full source revision for every run.

## Check shard results

Use a directory structure such as `runs/shard-000/out/`, with the original job lists beside their manifest. Run the audit with the same checkout used for evaluation.

```bash
python -m scripts.dojo_audit --manifest "$RUN_DIR/plan/manifest.json" \
    --runs "$RUN_DIR/runs" --output "$RUN_DIR/audit.json"
```

The audit checks unique IDs, file digests, schedules, native budgets and displacement records. It reports incomplete shards, errors, rejected plans, missing motion and timing separately. The first model request can be expensive. The cold and warm groups in this report approximate episode order under a single continuous worker per shard. For restarts or a mix of geometric and model decisions, use each trial's planner records and worker logs to identify the actual first model call.

### Experimental transfer checks

Use `python -m scripts.dojo_transfer` with the same arguments as `scripts.dojo_feedback` and a fresh output directory. Its generic pick path estimates the pinch point while the destination is decoded. It compares the reach to both endpoints, can stage a narrow object on a visible patch between the arms and checks finger aperture after lifting. An apparent miss leads to a fresh observation before the next attempt. Aperture is only a proxy for a retained grasp. The final success signal comes from the simulator.

This path can delay the first movement while waiting for the destination. Keep its results separate from earlier feedback runs and compare the same initial conditions and plan budgets.
