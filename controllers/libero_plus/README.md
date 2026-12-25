# LIBERO-Plus controller (version 545)

This folder holds the controller that produced the LIBERO-Plus score in the final results table, the list of its 10,030 episodes, and the outcome of each one.

The controller is a set of hand-written skill programs on calibrated RGB-D images. No part of it was trained on demonstrations. A frozen language model rewrites an instruction when no skill recognises it, which happened in 265 of the 10,030 episodes.

## Score

**9,446 / 10,030 = 94.18%** (95% Wilson interval 93.70 to 94.62). `python3 recount.py` recomputes it from `data/` with the standard library.

| Suite | Successes | Rate | | Perturbation | Successes | Rate |
|---|---:|---:|---|---|---:|---:|
| Spatial | 2,353/2,402 | 97.96% | | background | 1,076/1,076 | 100.00% |
| Object | 2,405/2,518 | 95.51% | | light | 1,130/1,142 | 98.95% |
| Goal | 2,407/2,591 | 92.90% | | noise | 1,560/1,601 | 97.44% |
| Long (libero_10) | 2,281/2,519 | 90.55% | | robot | 1,502/1,550 | 96.90% |
| | | | | language | 1,405/1,537 | 91.41% |
| | | | | camera | 1,442/1,599 | 90.18% |
| | | | | layout | 1,331/1,525 | 87.28% |

Every official variant was run once, with seed 7, 10 settling steps and step limits of 220 (Spatial), 280 (Object), 300 (Goal) and 520 (Long). There were no faults and no repeated episodes. Time from the first image to the first arm motion was 0.17 s at the median and 1.25 s at the 95th percentile. The arm did not move in 10 episodes, which count as infinite time.

### Limits

- **Inputs.** The controller receives exact metric depth from the simulator and the true camera intrinsics and pose, also after LIBERO-Plus moves the camera. The noise, light and background changes do not affect depth, so those rates do not show robustness to visual corruption in the sense used for RGB policies. One external camera is used and no wrist camera.
- **Robot perturbation.** The simulator's standard call that sets the initial state largely overwrites the perturbed start joints. After settling, the median hand shift is 1.3 to 6.1 cm, against 3.7 to 17.6 cm intended. The 96.90% must not be read as robustness to joint offsets of 0.1 to 0.5 rad.
- **Development on the benchmark.** The rules were written for LIBERO objects and wordings and tuned on 1,798 LIBERO-Plus episodes. Earlier versions were developed on further LIBERO-Plus episodes. The 6,418 variants with no recorded result from version 543 score 93.85%. Earlier AirDive versions were run on some of them, and all share the 40 base tasks used in development.
- **Version choice.** Version 545 was chosen over its predecessor 543 on 100 episodes that are also part of the full run. Without them the score is 94.32%.
- **Repeated scenes.** 5,356 episodes (noise, light, background, language) use only 40 different scene geometries. They score 96.55%. The camera, robot and layout episodes score 91.46%. Resampling the 40 base tasks gives a wider 95% interval, 92.6 to 95.6.
- **Seed.** There is one seed and one trial per variant. Other seeds were not run.
- **Higher published result.** Motubrain 2.0, trained on LIBERO demonstrations and using RGB only, reports 9,538/10,030 = 95.1%. RALLY reports 90.5% (mean over 40 tasks, longer step limits) and EVA 77.38% (2,016 episodes). Their inputs, episode counts and averaging differ from ours.

## Files

| Path | Contents |
|---|---|
| `controller/` | The controller, in the package layout of the run. `bench.py` runs one episode, `strategy.py` selects a skill, `fix545.py` is the last layer |
| `controller/server.json` | Name and SHA-256 of the language model and of the `llama-server` binary |
| `data/episodes.csv` | The 10,030 episodes in the order of the run, with step limits |
| `data/outcomes.csv` | Success, steps, first motion time, whether the language model was asked, and the SHA-256 of the first observation (RGB, depth, calibration) |
| `seals/run.json` | Configuration of the scored run, written before it started |
| `seals/code.json` | SHA-256 of the controller files and the four layers in order |
| `recount.py` | Recomputes the score |
| `run_plus.py` | Runs episodes and compares them with the recorded outcomes. Written for this release |
| `CHANGED.tsv` | The three files that differ from the run, with both hashes |

## How the code was matched to the score

1. `seals/run.json` has SHA-256 `65cede42df87577f9c519854358f91c25512c5518d428890c0142d9975269a39`, the seal logged for the full run. It names version 545, layer `fix545`, 10,030 episodes, and the version record `7f67d455...ff3c8e`.
2. That version record is made from `seals/code.json` by adding the layer name and writing sorted JSON. Rebuilding it from the local controller files gives the same `7f67d455...ff3c8e`.
3. The run used 138 controller files. The 74 included here are the ones the episode loop imports, plus `server.json`. Of these, 71 are byte-identical to the hashes in `seals/code.json` and three had private strings replaced.
4. The order hash in `seals/run.json` was reproduced from the full episode list before that list was reduced to `data/episodes.csv`.
5. With the files in this folder, nine episodes were run again on another CPU machine: one per perturbation type, one that asks the language model, and one recorded failure. All nine gave the recorded outcome and the recorded first observation. Eight took the same number of steps and one took 117 instead of 120. This is a check of the package, not a second measurement of the score.

## Running it

The scored run used Linux, Python 3.12.3, robosuite 1.4.1, MuJoCo 3.3.0, NumPy 1.26.4, SciPy 1.11.4, OpenCV 4.6.0, PyTorch 2.5.1 (CPU), scikit-image 0.26.0 and Mesa llvmpipe (LLVM 20.1.2). It used no GPU.

1. Install [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) at commit `4976dc3` with its assets, and put it on `PYTHONPATH`. Base LIBERO uses the same package name and must not be on the path.
2. Set `LIBERO_CONFIG_PATH` to a folder whose `config.yaml` points to that installation.
3. Install the ImageMagick 6 library (libMagickWand). LIBERO-Plus imports it at start-up, so every episode fails without it.
4. Install Mesa's software EGL driver. If other EGL drivers are present, set `__EGL_VENDOR_LIBRARY_FILENAMES` to Mesa's file, usually `/usr/share/glvnd/egl_vendor.d/50_mesa.json`.
5. Set `AIRDIVE_RUNTIME` to a folder with `model/Qwen3VL-4B-Instruct-Q4_K_M.gguf` and `llama/vulkan/llama-server`. The run used llama.cpp build 13410, commit `afaa31378`. The model runs on the CPU and reads text only.

```bash
python3 recount.py                                            # no simulator needed
python3 run_plus.py --out results --uid e40aa67a4fc61847      # one episode
python3 run_plus.py --out results --first 20                  # first 20 of the scored order
python3 run_plus.py --out results                             # all, finished episodes are skipped
```

An episode that stops with an error is reported, not saved, and tried again on the next run. The script then exits with status 1.

Commands are paced at 20 Hz of real time, so a heavily loaded machine can change the number of steps. The scored run took 41 s per episode on average with 12 jobs of eight parallel processes each.

## Left out

- Scripts that ran the job on the cluster, including the worker that handed out episodes. Their hashes are in `seals/run.json`. `run_plus.py` replaces them for single-machine use.
- The 64 controller files that this run did not import. They belong to other benchmarks, audits and reports.
- Development replays, tests, logs, images and raw per-episode archives.
- Benchmark files, instruction texts, assets and model weights. Get them from their authors.

`controller/bench.py`, `controller/plan.py` and several files in `controller/src/scripts/` also contain command-line entry points for older experiments. These need files that are not included. `controller/src/scripts/plus_live.py` can contact a remote text ranker. The LIBERO-Plus run imports that file but never starts the ranker.

## Provenance and licences

The controller is AirDive code, released under [Apache-2.0](LICENSE) like the rest of the repository. We found no third-party copyright notice, licence header or attribution in the 74 files. The remarks about `RPent` in `libero_jobs.py` and `adapters/libero.py` concern compatibility with the job order and folder layout of [another project](https://github.com/RLinf/RPent).

| Used at run time, not included | Licence |
|---|---|
| LIBERO-Plus, commit `4976dc3` | No licence found in its repository on 25 December 2026. None of its files or instruction texts are copied here. `data/episodes.csv` lists task numbers and perturbation types |
| LIBERO, the source of the 40 base task names | MIT |
| robosuite 1.4.1 | MIT |
| Qwen3-VL-4B-Instruct GGUF | Apache-2.0, according to its model card |
| llama.cpp, MuJoCo and the Python packages | See each project |
