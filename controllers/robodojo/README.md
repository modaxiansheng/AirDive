# RoboDojo: code and outcomes of the final run

These are the fixed programs, the controller around them, the start list and the per-start outcomes behind AirDive's RoboDojo score. The task programs come from [PyRUA-RSI](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/ef8fe6c570445f99156707b451555f14b755f1d0/integrations/xpolicylab/PyRUA_RSI). Of the 54 program files, 34 are unchanged and 20 differ. No language model runs during an episode. The only learned model is a frozen SAM 3 segmenter.

## Score

**62.29%**, the mean of five capability rates over 6,300 starts (42 tasks in 54 configurations, seeds 0, 1 and 2).

| Capability | Starts | Successes | Failures | Unresolved | Success (%) |
|---|---:|---:|---:|---:|---:|
| Generalization | 1,800 | 1,002 | 789 | 9 | 55.67 |
| Long-Horizon | 1,200 | 753 | 406 | 41 | 62.75 |
| Memory | 900 | 683 | 197 | 20 | 75.89 |
| Open | 1,200 | 682 | 518 | 0 | 56.83 |
| Precision | 1,200 | 724 | 428 | 48 | 60.33 |
| All | 6,300 | 3,844 | 2,338 | 118 | 61.02 pooled |

`python3 -I recount.py` recomputes this table from `outcomes.csv` with the standard library.

Read the score with these limits:

- The programs' authors report **82.82%** on seed 0 and **80.73%** on seed 2 with RGB input only. Our run is about 20 points lower, including on some unchanged programs. We have not explained the gap.
- PyRUA-Lean's online agent reports 52.91% with RGB-D on the same number of starts and seeds. The comparison is not paired, and that agent calls a language model during the episode.
- 118 starts have no verdict and count as failures. Counting them as successes would give 64.32%. The simulator rejected 45 of them at reset, before any robot action, in every attempt.
- 33 scored starts, all in `imitate_sorting_sequence`, use a reserve layout because the simulator reported the original one as unstable during execution. The rule was fixed before the run. All 33 failed.
- Development used these tasks and layouts, so they are not held out.
- The run used simulator depth and camera calibration. The 95% interval is 61.09 to 63.50 if starts are treated as independent. Starts of the same task are not independent, so the real uncertainty is larger.
- First measured motion came after 1.55 s at the median and 17.78 s at the 95th percentile, over the 6,143 starts with a measurement.

## Contents

| Path | What it is |
|---|---|
| `programs/` | The 54 task programs. The controller picks one from the instruction text |
| `MODIFIED_PROGRAMS.tsv` | SHA-256 of each program upstream, in the run and in this folder, with the line counts of AirDive's changes |
| `src/airdive_lean/` | Program loader, simulator bridge, session and `fixed_manifest.json`, which pins every program by hash |
| `src/*.py`, `src/sight_cpu.c` | RGB-D camera handling, wrist guard, SAM 3 transport and cache, faster kinematics and geometry |
| `src/airdive/` | The RoboDojo adapter and its data types |
| `src/pyrualean/` | The PyRUA-Lean modules that the controller imports, unchanged |
| `entry.py` | Runs one batch of five starts and checks each receipt. Uses `prefix.py`, `audit309.py`, `retry.py` and `extras.py` |
| `inputs/`, `extras.json` | The 6,300 starts in 1,260 batches, and the 165 reserve layouts |
| `outcomes.csv` | One row per start: task, seed, layout, status, success, layout scored, first motion |
| `lease.sha256` | The hash list sealed before the run. It also names files that are not included here |
| `CHANGED.tsv` | Files edited for publication |
| `SHA256SUMS` | Hashes of the files in this folder |

## Is this the code that ran?

`lease.sha256` was written before the first start (SHA-256 `e7dc6feaedc4dac4291be6ecccc271156797fd46c823497957da8dbb370d7624`). All 6,182 scored receipts record that hash. Each also records the hash of the program it ran, and all of them match the `run_sha256` column of `MODIFIED_PROGRAMS.tsv`. The receipts record adapter `d4fa96a5…` (`src/airdive/adapters/robodojo.py`) for 6,149 starts and `cf72d7eb…` (`src/reserve_adapter.py`) for the 33 reserve layouts.

Of the 110 sealed files included here, 99 are byte-identical to the seal, and `CHANGED.tsv` lists the other 11 with both hashes. In `src/sam254.py` two private paths became environment variables. Nine programs gained one comment line that marks them as modified by AirDive, and `fixed_manifest.json` pins their new hashes. Deleting that line gives back the program that ran. `src/airdive/` was outside the seal. The receipts confirm its adapter. `src/airdive/api.py`, which holds data types, has no hash in the receipts.

## Running it

You need:

- Linux, one NVIDIA GPU, gcc, and FFmpeg with libx264
- [RoboDojo](https://robodojo-benchmark.com) with its Isaac Sim environment, assets and XPolicyLab. PyRUA-Lean names RoboDojo commit `cb2a37d`. We did not verify that our installation equals it
- NumPy, SciPy, OpenCV, Pillow and PyYAML in the simulator environment
- a Python environment with PyTorch and the `sam3` package, and the gated `facebook/sam3` checkpoint (3,450,062,241 bytes)

```bash
bash src/build.sh                       # builds src/_sight_cpu.so
export AIRDIVE_SAM3_PYTHON=/path/to/sam3-env/bin/python
export AIRDIVE_SAM3_WEIGHTS=/path/to/sam3.pt
export AIRDIVE_DEVICE=0                 # used if CUDA_VISIBLE_DEVICES is unset
```

`entry.py` is the original runner and expects the directory layout of our machines, which a wrapper script created. The wrapper is not included. `execute()` lists the requirements: the working directory, `ROBODOJO_ROOT`, a private `TMPDIR` under `/dev/shm`, and at least 1.5 GiB free. To embed the controller elsewhere, follow `run_episode()`: reset the adapter, enter the three acceleration contexts, and call `airdive_lean.client_fixed.run_fixed`.

For this folder we checked that the Python files compile, the controller modules import, the C kernel builds, every program matches its pinned hash and the start list loads. We did not run a simulator episode from it.

## Left out

- Cluster submission, scheduling and monitoring scripts, and the job wrapper
- Raw receipts, logs, images and videos
- SAM 3 weights, RoboDojo, Isaac Sim and their assets
- Sealed modules that the controller does not import: older AirDive policies (`number239.py`, `rgb_regions.py`, `shape_regions.py`, `ramsteps261.py` and eight files in `airdive_lean/`) and the PyRUA-Lean modules for other robots, prompts and online agents
- The compiled `_sight_cpu.so`
- Later retests of the unresolved starts, which do not count toward the score

## Provenance and licences

| Part | Source | Licence |
|---|---|---|
| `programs/`, `src/pyrualean/` | [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) at `ef8fe6c570445f99156707b451555f14b755f1d0`, Copyright 2026 PyRUA-Lean Contributors | Apache-2.0 |
| `src/ik_fast.py`, `src/fast_sight.py`, `src/sight_cpu.c` | AirDive, derived from PyRUA-Lean | Apache-2.0 |
| Everything else | AirDive | Apache-2.0, as in the main repository |

`LICENSE.pyrualean` and `NOTICE.pyrualean` are the upstream files. The upstream notice says that parts of PyRUA-Lean derive from [RPent](https://github.com/RLinf/RPent), also Apache-2.0. It also describes MPL-2.0 files for the AgiBot G2, which are not included here.

**Modified files.** AirDive changed 19 of the 54 programs. The twentieth, `make_toast_random.py`, is a copy of upstream's `make_toast.py` and replaces upstream's separate program. Every changed file says so in its comments. `MODIFIED_PROGRAMS.tsv` lists them all with their hashes.
