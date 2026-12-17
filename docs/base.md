# LIBERO Base · 2,000 trials

[Explore the tasks](https://modaxiansheng.github.io/AirDive/#base-run) · [Full run](../results/base-2000.csv) · [Wait control](../results/base-wait-200.csv) · [Verification script](../scripts/base_report.py)

AirDive succeeded in **1,843/2,000 trials (92.15%)**. The slowest suite was Long. It accounted for 233 of the 285 starts later than 100 ms, all 17 cases without a measured displacement and 114 of the 157 failures.

| Suite | Success | First motion P50 / P95 (ms) | No motion | Started ≤100 ms and succeeded | Ranking used |
|---|---:|---:|---:|---:|---:|
| Spatial | 496/500 | 59.47 / 69.73 | 0 | 494/500 | 0 |
| Object | 496/500 | 15.13 / 15.76 | 0 | 496/500 | 0 |
| Goal | 465/500 | 66.33 / 145.04 | 0 | 425/500 | 50 |
| Long | 386/500 | 72.61 / 461.74 | 17 | 209/500 | 20 |
| All | 1,843/2,000 | 58.36 / 408.07 | 17 | 1,624/2,000 | 70 |

## Protocol

The four suites have ten tasks each. Each task uses initial states 0–49 and seed 2026. States 8–12 were evaluated first. The remaining 45 states complete the roster. Success comes from the environment under a budget of 220, 280, 300 or 520 native steps for Spatial, Object, Goal and Long respectively. All 2,000 trials have native outcomes. Developers used examples from these tasks to refine the controller. The results measure performance on familiar tasks across initial states. They do not establish generalization to unseen tasks.

The run used seven A800 SXM GPUs, a frozen Qwen3.5-4B text ranker, Mesa software rendering, 384 × 384 primary views, optional calibrated overhead views, ten settling steps and control paced at up to 20 Hz. The controller uses the transfer skill registry. It requests a ranking in every episode. In 1,930 trials a single match from language and RGB-D rules determined the skill while the model ran in the background. In 70 trials the controller used the ranking. All requested rankings returned. The 80-trial [earlier sample](../results/episodes.csv) uses a different evaluation setup and stays separate.

## What the clocks capture

- **First motion** starts at the control clock after reset and settling. It ends at the first returned step with at least 1 mm of right-hand displacement from the initial pose. This can include moving the arm out of the camera view or drift during a hold. A missing timestamp stays blank. Motion percentiles include unsuccessful trials with measured motion and use linear interpolation. The thresholded success rate uses all 2,000 trials.
- **First segment** marks the controller starting a motion segment. The first nonclearing segment excludes camera clearance. It can still be an approach or wrist alignment. Twenty trials lack this segment. On Object, first motion P95 was 15.76 ms while first nonclearing segment P95 was 1,158.09 ms.
- **Control end** records the last control stage in milliseconds. **Policy time** also includes waiting for any outstanding model reply. **Episode time** includes environment preparation. Episode P50 and P95 were 10.12 and 18.10 seconds. Model startup was recorded separately across 14 launches for the full run. Its median was 12.26 seconds.

## Matched control

The wait control covers the same 200 initial states as the first part of the full run. Each pair shares a job ID, instruction hash, settled-state hash and action budget. The 200 overlap rows are already in the full run. The wait records are separate.

| Dispatch | Success | Started ≤100 ms and succeeded | Motion P95 (ms) | Episode P95 (s) |
|---|---:|---:|---:|---:|
| Wait for ranking | 186/200 | 160/200 | 269.64 | 18.25 |
| Overlap ranking and control | 183/200 | 165/200 | 414.96 | 19.66 |

Both methods succeeded on 182 pairs. Overlap gained one success and lost four. Five more trials started within 100 ms and succeeded, but the tail was slower. Skill selection differs between the two settings. The initial overlap batch ran before the wait control on each worker. Both order and system load could affect latency. These measurements do not establish a general speedup.

## Verify the release

Run from the repository root with Python 3.10 or later. The checks use the standard library.

```sh
python -m scripts.base_report
python -m scripts.base_report --jobs > base-jobs.jsonl
```

The first command checks both tables against their file digests, validates each row and task roster, checks the matched controls, recomputes metrics and compares the website data to the CSV. The second prints job definitions sorted by suite, task and initial state. The order differs from the parallel evaluation order. Use `--write-site` to regenerate the browser data from the verified tables.

The CSV files retain numeric measurements, outcomes, flags and SHA-256 digests. Each ID is the first 16 hex digits of SHA-256 over the sorted job JSON. Source digests identify the original records. The public tables omit images, benchmark instructions, simulator states and private machine paths. Verification checks table integrity and reported arithmetic. Replaying the physics requires the simulator, assets and model. See [setup](setup.md) and [paired control](evaluation.md#paired-libero-execution) for the public evaluation tools. The published CPU comparison and the GPU run above use different execution environments.

## Rebuild the GPU schedule

The [schedule tool](../scripts/base_schedule.py) checks the ordered bytes of the 14 manifests and both public dispatch signatures without importing the simulator. It checks each job against the two published tables. Use the source checkout with LF line endings. To preview a shard, omit `--run`.

```bash
python -m scripts.base_schedule
python -m scripts.base_schedule --stage base200 --shard 0
```

For execution, this run has its own environment record. It differs from the earlier samples in the general setup guide.

| Process | Recorded environment |
|---|---|
| Simulator | Python 3.10.22, CPU Torch 2.13.0, robosuite 1.4.0, MuJoCo 3.2.3, NumPy 1.26.4, SciPy 1.15.3, OpenCV 4.11.0.86, PyOpenGL 3.1.10 |
| Rendering | Mesa llvmpipe 26.2.4, EGL device 0, two rendering threads |
| Ranker | Python 3.12.15, Torch 2.13.0+cu130, Transformers 5.10.4, safetensors 0.8.0, tokenizers 0.22.2, Qwen3.5-4B in BF16 |

Use the `libero.libero` package from the local LIBERO-PRO checkout at revision `eafdb809426b13153aa1e4c42d6601844217dfec`, its Base assets and a LIBERO configuration pointing to those assets. The runner imports the simulator package and the [compatibility module](../experiments/base/sim/libero_compat.py) in a fresh process. The simulator uses a CPU renderer and checks the live renderer name. The [ranker wrapper](../experiments/base/rank.sh) starts the specified model interpreter and uses its own Torch libraries. Set `AIRDIVE_MODEL_LD_LIBRARY_PATH` if the model environment needs additional CUDA library directories. Use a device assigned to the process. The launcher does not allocate GPUs.

The following example runs one shard with existing local dependencies. Replace the paths and the device selection with your own. Use the simulation interpreter as `python`. Other Mesa installations can place the EGL manifest and drivers in different directories.

```bash
export PYTHONPATH="/path/to/LIBERO-PRO${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH=/path/to/libero-config
export MESA_ROOT=/path/to/mesa
export __EGL_VENDOR_LIBRARY_FILENAMES="$MESA_ROOT/share/glvnd/egl_vendor.d/50_mesa.json"
export LIBGL_DRIVERS_PATH="$MESA_ROOT/lib/dri"
export LD_LIBRARY_PATH="$MESA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m scripts.base_schedule --stage base200 --shard 0 --run \
  --device 0 --python /path/to/model-env/bin/python \
  --weights /path/to/Qwen3.5-4B --output runs/base200-00
```

For the full roster run stages `base200` and `base1800` for shard indices 0–6. For matched controls, run `wait200` on the same shard between the two stages. Use a new output directory for every invocation. The control reuses the `base200` initial states. Hardware, concurrent load and intervening workloads can change timing. Running without `--run` needs only the standard library.

## Source provenance

The two frozen entry files and every schedule match the recorded run. The public package differs in two other files covered by the source fingerprint. The LIBERO adapter has a comment change with an identical Python syntax tree. The RoboDojo adapter has an additional compatibility change and does not execute during Base evaluation. The signatures below are distinct. The public launcher checks the public signature at startup. We have checked the schedule, source hashes and dispatch bindings. The 2,000 outcomes are from the recorded build.

| Dispatch | Recorded | Public |
|---|---|---|
| Overlap | `8186a0918b88768c644ab77f2b32806bfa19079b4699ecf38affa0d3dcb1deba` | `d8d760ffd2f6c8d7fbb60aa6e099b776459b2285be105245cdbe24cef91f703a` |
| Wait | `3a8ac22ec8d36691ff50f4a1268646cc3348477ef2b083e3def0d4c099dfbdc6` | `927e51fd3a44d078453a675ecd151c9c8bcdd2da26ed0d5f2522377aeabbbe2d` |
