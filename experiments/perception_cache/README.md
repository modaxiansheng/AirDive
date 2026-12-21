# RoboDojo perception cache controls

[ExactMasks](exact_masks.py) reuses segmentation responses for byte-identical RGB content, dimensions, prompt or point, and score threshold within one reset. [stage_cache](stage_cache.py) can separately reuse image features and repeated geometry measurements. These modules wrap a frozen backend. The upstream [PyRUA-Lean runtime and SAM3](../../docs/lean-fixed.md) must be obtained separately.

[plan.csv](plan.csv) records the development design. Every block has four periods in fresh processes with a shared task, seed, episode and step limit. Each row has `formal_credit=0`. There are 216 planned slots across 54 blocks. Slots give no evidence of execution, success or latency.

| Arm | Exact mask reuse | Extra image feature reuse | Geometry reuse |
|---|---|---|---|
| A | On | On | On |
| B | On | Off | On |
| C | Off | Off | On |
| D | Off | On | On |

Run `python3 -B experiments/perception_cache/check.py` from the repository root with NumPy installed. This verifies the frozen file digests and checks the design, mask cache invalidation, prompt isolation and image-state clearing with synthetic inputs. It does not run an inference backend or benchmark.

Use one wrapper per episode and clear its state at reset. The image hook replaces processor methods in place. Use an isolated process per arm. Geometry reuse requires identical calibration, masks, plane and priors. Check native action and outcome agreement separately before interpreting timing.
