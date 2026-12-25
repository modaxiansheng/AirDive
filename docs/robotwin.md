# RoboTwin

The controller behind the final 188/250 and its 250 starts are in
[controllers/robotwin](../controllers/robotwin/README.md). This page covers the
earlier adapter.

Use a local [RoboTwin 2.0 checkout](https://github.com/RoboTwin-Platform/RoboTwin)
with the evaluator interface at `ea8b2112`. RoboTwin's maintainers supply the
task descriptions, simulator and assets. The model provider supplies the
Qwen2.5-VL-3B-Instruct weights. Obtain these separately and follow their
respective licenses. Keep generated job lists and raw traces local because
both contain upstream instructions. The 250 starts of the final run are
published with credit to their sources in
[controllers/robotwin/NOTICE](../controllers/robotwin/NOTICE).

## Rebuild the job lists

From the AirDive root, set `ROBOTWIN_ROOT` to the checkout directory. This
step needs Python and PyYAML. It runs offline without loading a simulator.

```sh
python -m scripts.robotwin_roster --root "$ROBOTWIN_ROOT" --output configs/smoke
```

The generator reads `env_cfg/eval/all_tasks.yml` and the `full_description`
field in each task's JSON file. It removes literal angle brackets and keeps
all other text. It checks task order and all JSONL file hashes before writing.
A mismatch indicates that the local checkout or generator differs from the
expected inputs.

- `table32.jsonl` follows the ordered list of 16 tasks in `scripts/robotwin_roster.py`.
- `twin_a34.jsonl` and `twin_b34.jsonl` split the remaining tasks in upstream
  order, with 17 tasks in each file.

Each task uses seeds 0 and 1 in `demo_clean`, with the same instruction for
both seeds. AirDive passes this text as a custom instruction. Expert
screening is disabled, so solvability is unverified. This protocol differs
from evaluations that screen seeds or generate episode-specific instructions.

## Run and interpret

Use the RoboTwin Python environment with its assets installed and one visible
GPU. Export `ROBOTWIN_ROOT`, set `WEIGHTS` to the local model directory and
set `MODEL_PYTHON` to the Python executable for the model environment.

```sh
for batch in table32 twin_a34 twin_b34
do
  python -m scripts.tick_twin --jobs "configs/smoke/$batch.jsonl" \
    --output "runs/robotwin/$batch" --weights "$WEIGHTS" \
    --model-python "$MODEL_PYTHON" --mode stream --size 448 --max-plans 2
done
```

After each end-effector action, the adapter reads RoboTwin's `eval_success`.
If no action runs, `result.success` stays false without a native check. Report
such episodes as failures and identify them separately. Keep runtime errors
and missing records separate from completed episodes.

`first_motion_ms` measures elapsed wall time from controller start to the
first completed SAPIEN physics step at which the commanded arm's measured
pinch point has moved at least 1 mm from its initial position. This includes
planning and excludes model startup and scene reset. `command_motion_ms`
checks displacement only after complete actions. Include only observed
crossings in latency percentiles and report missing crossings separately.
The physics tick rate measures simulator throughput. A single arm command
can span many physics ticks.

## Coverage of the other 34 tasks

All 100 scheduled task and seed pairs were attempted once for scoring. A
simulator error can be retried during diagnosis. Only one record per pair
counts in the audit. No failed seed was replaced.

| Batch | Scheduled | Completed | Successes | Setup errors | No measured motion among completed trials |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial 16 tasks | 32 | 32 | 22 | 0 | 0 |
| Next 17 tasks | 34 | 31 | 0 | 3 | 6 |
| Last 17 tasks | 34 | 30 | 0 | 4 | 7 |
| All 50 tasks | 100 | 93 | 22 | 7 | 13 |

In the original group all 32 episodes used a specialized controller. Of the
61 completed extension episodes, 53 used generic control and eight used a
specialized controller. Eight completed episodes executed zero actions.
The initial group therefore overstates performance on the wider task set.

RoboTwin rejected both seeds for `dump_bin_bigbin`, `shake_bottle` and
`shake_bottle_horizontally`, plus seed 0 for `pick_diverse_bottles`, due
to unstable objects at reset. Those seven records lack a task outcome.
The incomplete batches are excluded from the main CSV. Timing is not pooled
across the SXM and PCIe devices used for the extension.
