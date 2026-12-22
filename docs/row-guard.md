# Optional row planning and missing box recovery

The experimental row controller uses the regular RoboTwin evaluation interface. It keeps the original plan if one exists. On the initial observation, it can recover an ambiguous row by checking the depth and appearance of square top surfaces and searching for a shared clear placement line. A later planning failure does not reopen the initial search. The controller does not change the default evaluation entry point.

Run from the repository root after setting up the simulator and your local model. Supply a new output directory for each run.

```sh
python -m scripts.twin_row_guard --help
python -m scripts.twin_row_guard --jobs "$JOBS" --output "$NEW_RUN" --weights "$WEIGHTS"
python -m unittest discover -s tests -p test_row_guard.py
```

The independent helper in `scripts/box_consensus.py` accepts a primary detection and one optional detection per crop, with all corners mapped to the original image. It never changes an existing box. For a missing box, it requires two agreeing windows at IoU 0.35 or higher. Competing supported boxes cause abstention. The helper does not launch a model or add a camera view.

```python
from scripts.box_consensus import complete

box, decision = complete(None, [([1, 1, 7, 7], 0.6), ([2, 1, 8, 7], 0.8)])
assert decision == "filled" and box == [2, 1, 8, 7]
```

These are development tools. A feasible motion or an extra detection does not establish episode success. No new weights or benchmark scores are included.
