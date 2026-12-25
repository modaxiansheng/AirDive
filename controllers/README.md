# Code behind the final scores

Each folder holds the controller that produced one score in [the final table](../results/final/README.md), the outcome of every start, and a script that recomputes the score with the Python standard library.

| Folder | Benchmark | Score | Recompute |
|---|---|---:|---|
| [libero_plus](libero_plus/README.md) | LIBERO-Plus | 9,446/10,030 = 94.18% | `python3 -IB controllers/libero_plus/recount.py` |
| [robotwin](robotwin/README.md) | RoboTwin 2.0 | 188/250 = 75.20% | `python3 -IB controllers/robotwin/recount.py` |
| [robocasa365](robocasa365/README.md) | RoboCasa365 | 62/90 = 68.89% atomic, 20/160 = 12.50% composite | `python3 -IB controllers/robocasa365/recount.py` |
| [robodojo](robodojo/README.md) | RoboDojo | 62.29%, mean of five capabilities | `python3 -IB controllers/robodojo/recount.py` |

The LIBERO, LIBERO-PRO and LIBERO-90 code is in the main packages of this repository. The code for sharing schedules between policies is in [experiments/camera_schedules](../experiments/camera_schedules/README.md) and [experiments/learned_policies](../experiments/learned_policies/README.md).

- The code was matched to the scored runs by SHA-256. Private paths and host names were removed, and `CHANGED.tsv` in each folder lists every edited file with both hashes.
- Each folder is separate. Some files share a name with a file elsewhere in the repository and differ in content, so do not merge them.
- Simulators, assets and model weights are not included. Each README lists what to install, which parts we ran again from the released copy, and which we did not.
- The code is under Apache-2.0. The RoboDojo programs derive from [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean), also Apache-2.0. Third-party notices are in the folders.
