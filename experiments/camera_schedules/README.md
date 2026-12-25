# When can two robot policies share a schedule?

Code and records for the paper *When Do Corrective Schedules Transfer Across Robot Policies?* In the schedule code and the camera-transfer study the corrective step is an extra camera view. The study with two learned policies is in [learned_policies](../learned_policies/README.md). Everything here runs on a CPU without a simulator.

| File | What it does |
|---|---|
| `schedules.py` | Optimal schedules, the exact sharing test, the closed form of the worst transfer loss, the query rule, and the range of rival scores over tied schedules |
| `check.py` | Tests the three theorems by brute force on small cases and recomputes the losses between Vision and Geometry |
| `outcomes.csv` | First-view and overhead outcomes of seven selector and motion pairs on 12 blocks of four requests |
| `transfer/` | 7,560 simulated episodes of the camera-transfer study and its independent recomputation |
| `declining/` | 16,026 simulated episodes of the ablation on skills that may decline, its recount, and the code change that defines the arms |

```sh
python3 -B check.py                                                  # standard library, about 20 seconds
python3 -B transfer/recompute.py transfer/episodes.csv.gz            # NumPy
python3 -B declining/recount.py declining/episodes.csv.gz            # NumPy
```

## Use it on your own policies

Run each request twice per policy, once from the first view and once after the extra view, and record success as 0 or 1.

```python
from schedules import increments, worst_loss, always_share, shared
a = increments((0, 0, 1, 1), (1, 0, 1, 1))   # policy A: the view rescues request 0
b = increments((1, 0, 1, 0), (1, 1, 1, 0))   # policy B: the view rescues request 1
worst_loss(a, b)      # 1: a schedule tuned for A can cost B one success
always_share(a, b)    # False
shared([a, b], 2)     # one schedule serves both once two views are allowed
```

## What the two studies found

**Camera transfer** (rules fixed before the outcomes, 600 held-out starts). A schedule computed from the first image alone, with one view per four requests, gained 0.46 successes per 100 requests over uniform allocation (95% interval −0.80 to 1.71 in the main analysis; the script here draws its own resamples and prints −0.82 to 1.73). The interval includes zero, so the rule has no shown value and the plan did not go on to test transfer.

**Skills that may decline** (LIBERO-Plus, 3,612 paired starts). When the added skills come first and may decline, 66 of 2,927 earlier successes are lost. When they must act on the closest candidate, 99 are lost (exact McNemar p = 1.0e-8). This comparison was chosen after an earlier one, on the original skill order, turned out to change only three starts. Neither arm is the controller used for the benchmark score.

`declining/declining.patch` applies to the [LIBERO-Plus controller](../../controllers/libero_plus/README.md): copy `decline.py` into `controllers/libero_plus/controller/` and run `patch -p1` there. The episode tables omit machine names and timings; nothing else was removed that the scripts use.
