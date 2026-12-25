# When do two learned policies need different schedules?

Code and outcomes for the learned-policy study of the paper *When Do Corrective Schedules Transfer Across Robot Policies?* (Section 4.2 and Appendix F.3). All results are in simulation.

A corrective step can rescue an episode or disturb it. We rank 27 LIBERO-PRO tasks by rescued minus broken successes on each policy's own 12 calibration starts, give the step to at most seven tasks with a positive count, and score the choice on 18 other starts. The even spread gives every task 7/27 of the step. Exchanging the schedules of π0.5 and OpenVLA-OFT loses **13.9 successes per 100 requests** (95% interval 6.8 to 21.4).

**What the step does.** The arm clears the camera, takes one overhead image, and our rule locates the object named in the command from simulator depth and camera pose. For π0.5 and OpenVLA-OFT the open gripper then moves to 10 cm above it. The learned policy then starts afresh. Geometry instead replans its grasp from the overhead image. For the learned policies most of the gain needs no new image: on 240 starts, 120 for each, they solve 91 without the step, 124 when the target comes from the first image and 129 when it comes from the overhead image. We credit the step, not the extra image.

```sh
python3 recount.py      # standard library, about a second
```

It recomputes the counts, the schedules, the values and the losses from the outcome of each of the 7,440 episodes, and stops if one of them disagrees with the paper. Its intervals use their own random draws and can differ from the paper by a few tenths.

| Never / always, 486 held-out starts | Never | Always | Rescued | Broken |
|---|---:|---:|---:|---:|
| Geometry (our program) | 332 | 371 | 47 | 8 |
| π0.5 | 281 | 347 | 121 | 55 |
| OpenVLA-OFT | 98 | 176 | 112 | 34 |

## Reading the result

- The loss is a missed gain. A borrowed schedule is worth about as much as an even spread (−0.8, −3.0 to 1.6).
- Task variants, whose command names a different object, supply 12.8 of the 13.9 points. On the 13 Position tasks the loss is 2.4 (0.0 to 7.1). We made this split after seeing the results.
- For Geometry alone, the intervals of the value and of both losses include zero.
- The evidence is 27 tasks and two sets of public weights, both trained by RLinf on LIBERO-130. Whole tasks tend to change together, so 7,440 episodes are not 7,440 independent trials.
- We fixed the starts, step, budget, analysis and criteria before the first counted episode, after seeing 816 trial episodes on development starts that are not counted here. Geometry's outcomes on 165 of 324 calibration and 240 of 486 held-out starts were known from an earlier study. Without those starts the loss over all six exchanges is 10.2 (5.8 to 14.8).

## Files

| Path | Content |
|---|---|
| `episodes.csv.gz` | One row per episode: policy, task, start, seeds, branch, outcome and steps. For the learned policies also the true target position and, with the step, the located one |
| `recount.py` | Independent recount from that table |
| `run/make_list.py` | Draws the starts and the 7,440 episodes from one seed |
| `run/look.py`, `run/split.py` | The step for the learned policies, and the control that locates the target in the first image |
| `run/vla.py` | Runs π0.5 or OpenVLA-OFT through RLinf's LIBERO environment |
| `run/geo.py`, `xfer/` | The Geometry program and the target rules that the step uses |
| `run/analysis.py`, `run/common.py`, `run/seal.py` | The analysis fixed in advance (it writes its table in Chinese), episode bookkeeping, and the seal over code and list |

In `episodes.csv.gz`, `branch` is `initial` (no step), `look` (the step) or `split` (the step with the target from the first image). `GeometryFB` is Geometry with feedback motion control. It chose the same five tasks as Geometry, so exchanging those two schedules costs nothing by construction. Times, machine names and constant columns are left out.

## Running new episodes

The Python files are the ones we ran, unchanged, and `xfer/plan.json` keeps only the part they read. Comments mention `RULES.md` and other internal notes that are not included. Launch scripts and path settings of our servers, simulators, assets and weights are not included, and we have not run new episodes from this folder. You need:

- [RLinf](https://github.com/RLinf/RLinf) and RPent with LIBERO-PRO, and the RLinf weights for π0.5 and OpenVLA-OFT on LIBERO-130, linked as `weights/pi05` and `weights/openvla-oft` in this folder.
- The root of the [GitHub repository](https://github.com/modaxiansheng/AirDive), `run/` and `xfer/` on `PYTHONPATH`, and `RPENT_ROOT`, `LIBERO_CONFIG_PATH`, `MACHINE` (any label) and `XFER_DATA` (an empty folder) in the environment.
- For Geometry, Mesa software rendering with CUDA hidden (`CUDA_VISIBLE_DEVICES=""`, `LIBGL_ALWAYS_SOFTWARE=1`). `xfer/sim.py` also needs `soft`, a small module that reports the renderer, and `xfer/code.sha256`, a list of file hashes. Neither is included.

The environment construction and policy settings in `run/vla.py` follow the published RPent and RLinf configurations.

`run/common.py` hashes every file of `run/` and `xfer/`. The published seal also covered our launch scripts, so the hash differs here. Run `seal.py` for a new seal.
