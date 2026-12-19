# Optional fixed programs on the RoboDojo host

This adapter runs a pinned, separately installed [PyRUA-RSI](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/ef8fe6c570445f99156707b451555f14b755f1d0/integrations/xpolicylab/PyRUA_RSI) program. These are task-specific programs developed and selected with simulator feedback. The solver and digit templates come from the upstream project. Any result from this path must identify that dependency and its development protocol. Keep these results separate from the online model comparison. This path cannot establish zero-shot performance on unseen tasks.

Use the existing Lean host and an installed simulation with a fresh adapter reset. Keep the Apache-2.0 upstream checkout and its license intact. The adapter checks each source file against a SHA-256 digest before handing it to the upstream single-cell runtime. The runtime is intended for these fixed reviewed sources only.

```python
from airdive_lean.fixed import run_fixed

programs = lean_root / "integrations/xpolicylab/PyRUA_RSI/programs"
try:
    observation = adapter.reset()
    result = run_fixed(adapter, observation, output_dir, programs=programs)
finally:
    adapter.close()
```

The equation solver works without a segmentation provider. The other 53 files contain mask-dependent calls. The adapter refuses them before motion unless a provider with a callable `segment` method is passed as `segmenter=`. A geometric substitute for SAM3 changes the method and should be identified in reports. It must support text and pixel prompts and use the current public observation only.

The dispatcher sees the natural-language instruction. Matching instructions on standard and random layouts always select the same program. Eleven of the twelve random programs are identical to their standard counterparts. Random toast therefore uses the standard program even though upstream has a separate one. The program sees RGB and joint state. All image depth and calibration buffers are removed from its observation. The upstream RGB robot derives its own camera parameters from the embodiment and joint state. AirDive supplies actual gripper aperture feedback, the action budget and the final simulator verdict.

Inspect `fixed.cell`, `fixed.primitive_calls`, `ledger`, and `native` in the result. A top-level session call may contain many primitives. A cell returning normally does not establish task success. Only the native verdict counts. A failed preflight is missing coverage and must stay in the evaluation roster. Use a fresh output directory per attempt. The host checks time between commands. External providers and the enclosing worker require independent timeouts.

To exercise the original equation program using a synthetic camera and in-memory joint feedback, set `PYRUA_LEAN_ROOT` to the pinned checkout, add its `src` directory to `PYTHONPATH`, and run `python -m pytest -q tests/test_lean_fixed.py`. The synthetic image contains no equation. This test checks motion, accounting and preservation of failure.

## AirDive RGB mask diagnostic

The [RGB region provider](../airdive_lean/rgb_regions.py) uses colour, connected components, spatial descriptions and pixel prompts. It cannot resolve arbitrary semantic labels. Texture and occlusion can produce wrong masks or explicit misses. Its scores describe mask geometry and should never enter task scoring.

For the RGB screening variant, use the [camera setting](lean-rgbd.md#number-card-pilot) before a fresh reset and pass a new provider to the host. Keep the source programs in the upstream checkout.

```python
from airdive_lean.rgb_regions import RegionSegmenter

result = run_fixed(adapter, observation, output_dir, programs=programs,
                   segmenter=RegionSegmenter())
```
