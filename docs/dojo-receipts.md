# Synchronous RoboDojo action receipts

This optional controller runs a single complete plan at a time. It reuses the [RoboDojo setup](robodojo.md), head RGB-D, calibration, instruction, encoders, local frozen Qwen3.5-4B worker and native X5 adapter. The existing controllers and recorded results are unchanged. The examples below describe a development interface. Unit tests use synthetic observations and actuator responses and provide no benchmark score.

## Run in an existing local environment

Use the simulator Python, local checkpoint, worker Python, assets and job list prepared in the [setup guide](robodojo.md). Use a new output directory. The runner accepts RoboDojo jobs only. There is no endpoint option.

```sh
"$SIM_PYTHON" -m scripts.dojo_receipts \
    --jobs "$RUN_DIR/first.jsonl" --output "$RUN_DIR/receipts" \
    --weights "$QWEN_DIR" --model-python "$MODEL_PYTHON" \
    --mode serial --max-plans 2 --frames --fail-fast
```

The default limit is two planning turns. Set it to one to disable replanning. The maximum is four, including rejected proposals. The native step limit is unchanged. One plan can involve multiple waypoints and native steps. The controller refuses a multi-press sequence. It waits for a complete plan before approaching, which can increase initial latency relative to streaming. Geometry-based skills can run without requesting a model response.

## What the records mean

Each active target uses one monotonic sequence number and one native step. The synchronous acknowledgment includes measured position, gripper aperture, residual distance, native end bit, budget flag and timestamps. A duplicate, skipped or malformed command cannot advance the clock. An interrupted native call closes the action channel. Runtime exceptions propagate to the existing error logger without assigning a score.

| Field | Meaning |
|---|---|
| `plans` | Full proposal, observation digest, timing and any rejection. Local geometric decisions retain their own model tags. |
| `native_steps` | One acknowledgment per active step. The target is in the corresponding `moves` interval, with `at_step < sequence <= at_step + steps`. |
| `receipts` | One record per planning turn, including its reason, measured progress, remaining budget and action status. |
| `outcome` | Final interpretation of the execution and the one native verdict. |
| `result` | Original terminal score and success supplied by the adapter. |

Only the final adapter call can establish `native_success`. The native end bit can also indicate a limit. Success on the last step takes precedence over `budget_truncated`. A less specific `executed_unconfirmed` means commands ran without a native win or a more specific observed failure. A zero-step refusal after a failed motion leaves the earlier physical diagnosis visible. Return-home steps consume the same native budget and stay in `result.home_steps`, outside the active-step log. The policy clock includes local inference, observations, receipt handling, return home and final scoring. Model startup and reset are logged separately.

## Replanning boundaries

- A stalled waypoint or a large measured alignment error can yield `blocked`. It does not identify which object, collision or solver issue caused the residual.
- A nearly closed gripper after lifting is an `empty_grasp` proxy. A fully open gripper is `grasp_unconfirmed`. Aperture alone cannot establish whether an object is retained. The thin-slot skill uses its own aperture checks.
- A failed generic pick or lift allows at most one extra pinch per episode, after observing the scene again and checking the completed retreat and open fingers. The new proposal must preserve the source and destination within 20 normalized units. It must support a different contact from depth. The allowed horizontal change is at most 65 mm and the vertical change at most 40 mm. A change below 8 mm horizontally also requires at least 15 degrees of jaw rotation, accounting for half-turn symmetry.
- A handoff or another object in an explicit sequence can use a later turn. A repeated sensor frame after placement or a near-identical proposal stops execution. A failed attempt cannot increment the release count. The controller never uses intermediate rewards to decide what to do.

Run the unit tests with `python -m pytest -q tests/test_dojo_receipts.py`. They exercise the original job runner and record audit using simulated sensor arrays, an in-process test planner and a deterministic arm stub. Compare controllers only after matching inputs, planning budgets, instrumentation and timing modes in separate native evaluations.
