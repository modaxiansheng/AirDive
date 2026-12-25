# RoboCasa365: code of the final run

This folder holds the controller, skills, configuration, list of starts and per-episode outcomes of the final AirDive run on RoboCasa365 Target50 (RoboCasa 1.0.1). The package is called `cp543m6z`.

A fixed text rule sends each instruction to one of 13 hand-written parts, or refuses it. The parts work from RGB-D images, camera calibration and robot state. Some parts ask a frozen Qwen2.5-VL-3B-Instruct on the CPU to match a name to an object. Nothing was trained for this benchmark.

## Score

| Task group | Wins | Rate | 95% Wilson interval | PyRUA-Lean without a VLA | Other published results |
|---|---:|---:|---:|---:|---|
| Atomic, 18 tasks x 5 starts | 62/90 | 68.89% | 58.72-77.51 | 65.6% (59/90) | Auriga 92.2%, OpenRUA 61.1% |
| Composite, 32 tasks x 5 starts | 20/160 | 12.50% | 8.24-18.52 | 20.0% (32/160) | Auriga 62.5%, OpenRUA 26.3% seen and 28.1% unseen |

`python3 -I recount.py` recomputes both scores from `outcomes.csv`.

### Limits

- The composite score is below the PyRUA-Lean baseline (p about 0.07). The atomic lead is three wins and is not significant (p about 0.63). Auriga is higher on both groups.
- This was not a blind test. Earlier versions ran on the same 250 starts (29/90 and 5/160, then 50/90 and 15/160), and we saw their results per task while developing new parts. Parts were chosen by paired runs on separate development starts.
- Each start was run once in the final run. Four wins came from a second try inside the same episode.
- The controller refuses 105 of the 250 starts because it has no skill for the instruction: 100 composite starts and the 5 `CloseBlenderLid` starts. They count as losses.
- Depth and camera calibration are exact values from the simulator. The part `v1` also reads the poses of the robot's own hand and base from the simulator, and some of its skills hold the environment handle.
- The runs use the target kitchens with five starts per task. The official leaderboard uses the pretrain kitchens with 50 per task, so the scores are not comparable. Our seeds are not the same scenes as those of the baselines.
- The intervals treat starts as independent. Starts of one task are related, so the real uncertainty is larger.
- `first_motion_ms` was measured with pictures drawn only on demand. Do not compare it with other benchmarks.

## Files

| Path | Content |
|---|---|
| `outcomes.csv` | One row for each of the 250 starts: task, seed, success, part, steps, step budget, first motion, instruction, stop reason |
| `recount.py` | Recomputes the score with the Python standard library |
| `CHANGED.tsv` | Files that differ from the measured ones, with both SHA-256 values and the reason |
| `THIRD_PARTY_LICENSES.txt` | Licence texts of robosuite and RoboCasa |
| `rt/target250.json` | The 250 starts (split, task, seed, episode) |
| `rt/episode.sh`, `rt/run.py` | Entry point for one start |
| `rt/boot.sh`, `rt/py.sh`, `rt/site/` | Environment, Python wrapper, network block |
| `rt/route.py` | Changes three simulator source files in memory, after checking their digests |
| `rt/judge*.{sh,py}` | Optional shared Qwen process for several episodes |
| `rt/ws/AirDive_20261217/cp543m6z/` | The controller: `program.py` chooses the part, `manifest.json` lists the parts, `parts/` holds the skills |
| `rt/ws/AirDive_20261217/pairs194/`, `lean543ux/` | Shared AirDive modules and the mug and tray skills used by the part `v1` |

Keep the folder names. The code finds its neighbours by relative path and checks digests before each run, so an edited file is refused until its digests are updated.

## What it needs

None of the following is included. This is a record of the measured setup, not a one-command install.

- Linux on x86-64. About 15-18 GB of memory for each loaded copy of the language model. No GPU.
- An environment at `env/` beside `rt/`: Python 3.11.14, mujoco 3.3.1, numpy 2.2.5, scipy 1.15.3, opencv-python 5.1.0.95, gymnasium 0.29.1, PyOpenGL 4.0.0, numba 0.61.2, transformers 4.57.1, torch 2.7.1 (CPU), torchvision 0.22.1 (CPU), pillow 13.0.0. robosuite's and RoboCasa's own dependencies are also needed.
- `src/robosuite`: https://github.com/ARISE-Initiative/robosuite at `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`.
- `src/robocasa`: https://github.com/robocasa/robocasa at `7bfc60c9d26c02506d4265cbe0e86b35e6e25d42`, with its assets.
- `rt/lib/`: the glibc loader `ld-linux-x86-64.so.2` and libraries, with software Mesa 25.2.8 and LLVM 20.1.2; `rt/egl/50_mesa.json`: the matching EGL vendor file; `rt/numba/`: a writable cache folder.
- `rt/ws/rc365_20261216`: a link to the folder that holds `src/`.
- `rt/ws/robotwin_20261216/checkpoints/Qwen2.5-VL-3B-Instruct`: the weights, revision `66285546d2b821cf421d4f5eb2576359d3770cd3`. `program.py` compares sizes and modification times of the two weight files with `pairs194/weights.meta`, so set them after the download:

  ```bash
  touch -d @1797429431 model-00001-of-00002.safetensors
  touch -d @1797431149 model-00002-of-00002.safetensors
  ```
- `rt/ws/robotwin_20261216/env_lb/bin/python`: the Python that part `v1` uses for its language model. On the first server it had torch 2.8.0, torchvision 0.23.0, transformers 4.51.3, tokenizers 0.21.4 and numpy 1.26.4. We found no record of what stood at this path on the machine of the final run.

One start:

```bash
rt/episode.sh rt/ws/AirDive_20261217/cp543m6z CloseFridge 1 out/CloseFridge_1 --lazy --public
```

The result is `out/CloseFridge_1/receipt.json`. The final run used these options, with a limit of 3,600 s per start and seven episodes at a time sharing 12 cores, 48 GB and one Qwen process. `--public` is required for the 250 listed starts and refused for others.

## Relation to the measured files

The final run recorded these SHA-256 values in all 250 receipts:

| Item | SHA-256 |
|---|---|
| `seal.sha256` of the package | `b1592f0fecb09a31756c53ff4ddb32fb5456a5c3da132f1e0292cfdbc5dcfaf7` |
| Program digest | `0071b87407daddeb8420b9ffb6c5784ef2999073b99c1b1b56801a3a0123e8b1` |
| `seal.sha256` of the batch, which also covers the `rt/` scripts | `c71d37943bdb8aa1c2a5b4ca4b9cb2a78cfe947a7060e8314c795d9b800f6c7a` |

Of the 396 files in `rt/`, 351 are byte-identical to the measured ones. The other 45 are in `CHANGED.tsv`: private paths and server names were removed, one folder and two data files were renamed, and the lists of digests were updated to match. `meta.json` and `seal.sha256` here therefore carry new values. No control rule, threshold or skill was changed.

On the published copy we checked that every Python file compiles, that the package passes its own integrity check, and that all 250 instructions go to the same part as in the final run. **We did not run the published copy in the simulator again.**

## Left out

- The package's older server launcher (`gate.py`, `launch.sh`, `env.sh`, `pyhost.py`, `route.py`, `overlay537.py`, `order.json`, `plan.json`, `summary.py`). The final run used `rt/` instead.
- Cluster submission, monitoring, audits, development probes and tests that need private files.
- Files of `pairs194` and `lean543ux` that this controller does not use, and one offline helper with its data file (`frames.py`, `mount.npz`) in two parts.
- Raw receipts, logs, images and videos. `outcomes.csv` was taken from the 250 receipts.
- Simulators, assets, model weights and system libraries.

## Provenance and licences

- The AirDive code is under Apache-2.0, as in the `LICENSE` file at the top of this repository. We found no third-party headers or notes of copied code in these files. The source folder has no commit history, so this rests on the files and working notes.
- From robosuite (MIT): `tool.json` and `nominal445.json` hold convex-hull vertices computed from its Panda `hand.stl` and `finger.stl`; the two `arm_meshes.txt` files quote ten lines of its Panda robot XML and list mesh digests; `rt/route.py` quotes one line of `robosuite/models/base.py`.
- From RoboCasa (code MIT, assets CC BY 4.0): `rt/route.py` quotes four short code fragments of `objects.py` and `counter.py`. No asset is included.
- Qwen2.5-VL-3B-Instruct is distributed by its authors under the Qwen Research License, which restricts commercial use. No weights are included.
