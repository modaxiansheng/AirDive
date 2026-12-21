# RGB prompt controls

[shape_regions.py](shape_regions.py) extends the existing [RGB region segmenter](../../airdive_lean/rgb_regions.py) with geometric shape filters. [ordered299.py](ordered299.py) provides an optional ordered look-ahead window over the current image. This source snapshot is independent of the cache ablation plan. No performance claim follows from importing these modules.

From the repository root, use the core dependencies and both sibling directories on the import path.

```sh
PYTHONPATH="$PWD/airdive_lean:$PWD/experiments/rgb_controls" python3 -B -c 'import ordered299, shape_regions'
```

Use an isolated controller and close the ordered worker at the end of the episode. Keep the RGB heuristic and learned segmentation runs separate.

The simulation-only [transfer controller](tswap.py) checks for an unchanged motion budget and measured pose before replanning a refused parking move. It uses RGB-D regions. Its optional parking branch requires the external PyRUA-Lean RoboDojo kinematics module. Keep these experiments separate from the fixed RGB program study.
