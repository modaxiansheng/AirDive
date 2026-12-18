# Finding the remaining block after a handoff

On an unordered three-block task, the arm sometimes placed the first block correctly and then lost sight of the last one. A second failure happened when several small, square distractors became visible after a handoff. We tested whether the first observation could tell the controller where to look again.

## Controller

[The optional controller](../scripts/dojo_stack_recovery.py) uses the current RGB-D frame, camera calibration, arm state and instruction. It leaves ordered and color-specific requests to the standard feedback path. It uses no training or weight updates.

1. Search for exposed, nearly square surfaces whose heights, widths and separation agree with an unordered three-block stack.
2. After a verified first proposal, retain the intended base and the face of the untouched block. After a placement, require a fresh view of a double-height surface at the base.
3. If ordinary proposals fail, look for the last block at its original location or the recorded handoff site. The local variant projects a search window around that site, fits a top face to current depth and rejects inconsistent heights, areas, centers or obstructions.
4. Before approaching, check both contacts with the existing gripper estimator. When no usable proposal survives, the standard feedback controller can still call frozen Qwen3.5-4B.

The layout number, evaluation score and object state from the simulator are inaccessible to this selection logic. A handoff coordinate only defines the search area.

## Six development layouts

These layouts were used for diagnosis. The [run ledger](../results/stack-recovery.csv) retains native success, home status, inverse-kinematics misses, model calls, per-turn selection reasons and timing. A successful trial can still miss the additional return-home check.

| Measurement | Single-frame consensus | Tower reference |
|---|---:|---:|
| Native successes | 2/6 | 3/6 |
| Native successes with a confirmed return home | 0/6 | 0/6 |
| Planner calls | 9 | 6 |
| Runs without a planner call | 2 | 3 |
| Median first motion | 243.11 ms | 251.98 ms |
| Median episode including reset | 58.69 s | 75.82 s |

First motion is the first measured displacement of at least 1 mm by the active arm after control starts. All twelve runs moved. None both moved within 100 ms and solved the task. Process startup is separate. The earlier runs were interleaved with another controller across two sessions. The reference variant used one session. Session position does not identify the first model request. In the tower-reference run on layout 13, the first actual model request of the session coincided with a 45.49 s first motion, the slowest of the six. The model returned overlapping source and destination boxes and the task failed.

The same six layout and seed pairs had matching initial depth, calibration, arm state and instruction, but **all six initial RGB images differed**. We cannot attribute the aggregate differences to the controller alone. These trials do not change the 54-configuration benchmark result.

On layout 9, the first 158 commands and feedback records agreed. At the next decision, the reference resolved the block after handoff. Its run scored 100. The earlier run scored 15. On layout 21, the reference recovered the untouched block after 65 matching steps but lost it after transfer. Both runs scored 15. Replaying each saved input through the two selectors reproduced both decision differences. That replay stops at the first divergence and cannot score an unexecuted action.

## Two selected handoffs

The local search was checked separately on layouts 9 and 21, the two known handoff cases. Both scored 100 without a model call. Neither met the additional home check. Only layout 21 required the new local search. It previously scored 15. The receiving arm released the block at step 206. The earlier attempt had closed on empty space. Layout 9 repeated all 235 commands and feedback steps of the successful path. Both pairs had different initial RGB images. The table above stays fixed at six trials per mode.

Both layouts had already informed the design. These two trials check a specific repair and offer no estimate of performance on other layouts. They are listed separately as `local` in the ledger.

## Running the three modes

Use the [local simulator and model setup](robodojo.md#local-requirements). Generate the development jobs from the ledger. The full six-case runs use the same seeded order. The local handoff check is restricted here to the two selected diagnostic cases.

```bash
python scripts/verify_stack_recovery.py
python - "$RUN_DIR" <<'PY'
from pathlib import Path
import csv, json, sys

with open("results/stack-recovery.csv", newline="") as f:
    cases = [r for r in csv.DictReader(f) if r["mode"] == "memory"]
for name, rows in [("six", cases), ("handoff", [cases[2], cases[5]])]:
    with (Path(sys.argv[1]) / (name + ".jsonl")).open("x") as out:
        for r in rows:
            job = dict(suite="robodojo", task="stack_blocks_random",
                       episode=int(r["episode"]), seed=int(r["seed"]))
            print(json.dumps(job), file=out)
PY

run_stack_study() {
    local jobs="$1" label="$2"
    shift 2
    "$SIM_PYTHON" -m scripts.dojo_stack_recovery \
      --jobs "$RUN_DIR/$jobs.jsonl" --output "$RUN_DIR/$label" \
      --mode stream --max-plans 4 --size 448 --frames \
      --model-python "$MODEL_PYTHON" --weights "$QWEN_DIR" --fail-fast "$@"
}
run_stack_study six consensus --no-memory
run_stack_study six memory --no-local-handoff
run_stack_study handoff local
```

Use fresh output directories. The public wrapper isolates the stacking changes from unrelated experimental controllers. Replaying the archived observations checks proposal selection. A fresh simulator run can have different rendering, scheduling and cold-start costs.
