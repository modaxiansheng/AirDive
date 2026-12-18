# Number cards in RoboDojo

**132 of 150 native successes (88%) on one development task.** This result uses a separate button controller. The [54-configuration evaluation](checkpoint.md#where-the-controller-struggles) includes [nine additional inputs](../results/dojo-extensions.md) for 213/3,933 scored episodes. No single-task repairs are added to that score.

[150 records](../results/checkpoint/dojo-number.csv) · [Sequence and contact logic](../scripts/dojo_number.py) · [Record checks](../scripts/number_report.py)

| Seed | Native wins | Scored | No motion |
|---|---:|---:|---:|
| 0 | 44 | 50 | 4 |
| 1 | 45 | 50 | 3 |
| 2 | 43 | 50 | 4 |

The roster includes eight pilot inputs and 142 additional inputs. It covers layout IDs 0–49 per seed. The first RGB file hashes are all distinct. The instruction and the first non-RGB observation archive hash are identical across the 150 trials. That archive includes depth, calibration, table height and proprioception. Layout IDs alone do not demonstrate generalization to new geometry.

## What changed

The controller reads two cards from a head RGB-D view. It sorts the buttons in visual order and confirms each entry, including zero. The general controller uses a different default confirmation rule. The study version approaches each button in stages, measures tracking and finger separation during the descent, then checks the release before another press. It has no access to hidden task counters. The study also uses a different fallback path from the main run, so the comparison cannot isolate a single change.

The RGB-D count route handled 132 cases and succeeded on all 132. The other 18 went to the frozen Qwen3.5-4B fallback. None succeeded. The later [card review](dojo-card-review.md) was absent from these rollouts. The rule route and model fallback see different inputs, so these counts do not compare them on equal difficulty.

Across 73 IDs shared with the earlier controller, successes rose from 2 to 64. Both earlier wins were retained. Instructions matched on all 73. The 10 first-frame file hashes available for comparison differed, with the remaining 63 unavailable. These are matches on task, seed and layout ID only.

## Timing and scoring

- First-motion P95 was 180.1 ms across the 139 trials with at least 1 mm displacement. The other 11 remain in the success denominator. Full-episode P95 including reset was 52.8 s.
- The simulator returned native success during the return movement on all 132 wins. All recorded 16 return steps. **Zero of the 132 also passed the separate local joint and gripper check.** The native return condition evaluates end-effector pose. The extra check tests a tighter joint-space condition. No native reward thresholds were changed.
- We matched the study entry point to 37 stored first observations. It reproduced 23 button sequences and declined to read the other 14, matching the historical decisions. The public launcher uses the current shared simulator adapter and has its own fingerprint. We have not repeated the 150 rollouts with that packaging.

## Run the checks

```bash
python -m scripts.number_report
python -m pytest -q tests/test_dojo_buttons.py
```

To use the dedicated development entry point, follow the [RoboDojo environment setup](robodojo.md) with your existing assets. The example below creates a full single-task roster. The original evaluation used 12 batches of varying sizes. Preserve the batch boundaries from the CSV for cold-start comparisons. Service startup and machine load can change the timings.

```bash
mkdir -p "$RUN_DIR"
for seed in 0 1 2
do
    "$SIM_PYTHON" -m scripts.robodojo_jobs --root "$ROBODOJO_ROOT" \
        --task press_by_number --seed "$seed" --full
done > "$RUN_DIR/numbers.jsonl"
export AIRDIVE_OBS_DIR="$RUN_DIR/numbers/frames"
"$SIM_PYTHON" -m scripts.dojo_number --jobs "$RUN_DIR/numbers.jsonl" \
    --output "$RUN_DIR/numbers" --mode stream --size 448 --max-plans 4 \
    --weights "$QWEN_DIR" --model-python "$MODEL_PYTHON" --frames --fail-fast
```
