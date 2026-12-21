# Development event logs

This snapshot contains **2,293 records across 81 batches and 1,133 distinct job definitions**. A job may appear in multiple batches, retries, diagnostic runs or controller comparisons. Pooling the rows into a benchmark success rate would count some jobs more than once. Use the [score tables](../README.md) for benchmark denominators.

## Verify every record offline

From the repository root with Python 3.9 or newer, run the following command.

```sh
python3 -IBS results/development-logs/check.py
```

The checker verifies [SHA256SUMS](SHA256SUMS) for [index.csv](index.csv) and the ten JSONL shards, then checks every event against the corresponding index row. It verifies order, identifiers, suite, variant, record type, Boolean verdicts, steps and move and plan counts. It also checks the aggregate counts of 18,064 moves, 407 plans and 1,403 tick commands at the top level. Nested comparison arms are excluded from these counts. Verification covers the released bytes and internal consistency. It cannot establish that a simulator produced the reported outcome.

## Locate a record

`record` is one-based. Records 1–250 are in [events-00.jsonl](events-00.jsonl), followed by eight more shards of 250 rows each. The last 43 are in [events-09.jsonl](events-09.jsonl). Each line holds one JSON object. To inspect a record locally, set `record` to a number from 1 through 2,293.

```python
from pathlib import Path
import json

record = 251
shard, offset = divmod(record - 1, 250)
path = Path("results/development-logs") / f"events-{shard:02d}.jsonl"
event = json.loads(path.read_text(encoding="ascii").splitlines()[offset])
assert event["record"] == record
print(event["batch"], event["job"], event["kind"], event["result"])
```

`batch` aliases the source directory. `job` aliases the canonical JSON job definition. Both labels are local to this export. They cannot be joined to IDs in other releases. The `moves` and `plans` columns count the exported top-level arrays. A zero count can also mean that the source omitted this instrumentation.

| `kind` | Rows | Interpretation |
|---|---:|---|
| `binary` | 2,200 | Top-level `result.success` is Boolean. Index values 1 and 0 encode true and false. |
| `reward` | 3 | Continuous dm_control reward measurements. |
| `error` | 10 | Execution records without a scored outcome. |
| `candidate` | 12 | One nested candidate execution. |
| `comparison` | 12 | Nested `original` and `candidate` executions for the same record. |
| `displacement` | 56 | Motion diagnostics. |

Only the 2,200 binary rows have a top-level success label. A blank label means there is no top-level binary verdict. **`failure_reported` is a diagnostic flag.** It records whether the original failure field had a truthy value. Of the 761 binary failures, 391 have the flag set and 370 do not. Likewise, `reported_error` indicates the presence of a truthy error field. For nested comparisons read the results on each arm separately.

## Coverage

| Group | Binary rows | Other rows |
|---|---:|---:|
| LIBERO Base, four standard suites | 602 | 1 error, 12 candidate, 12 comparison |
| LIBERO-90 | 90 | 0 |
| LIBERO-PRO | 622 | 0 |
| LIBERO-Plus | 673 | 2 errors, 56 displacement |
| RoboTwin | 115 | 7 errors |
| RoboCasa | 90 | 0 |
| robosuite | 6 | 0 |
| Gym ALOHA | 2 | 0 |
| dm_control | 0 | 3 reward |

**`variant=base` includes the 90 `suite=libero_90` rows.** For the four standard Base suites, filter by both variant and suite. To further restrict the selection to executions with a top-level verdict, add `kind=binary`. The [RoboDojo snapshot](../robodojo-snapshot/README.md) uses a separate schedule and audit.

## What the export preserves

The [exporter](../../scripts/export_development.py) selects numeric measurements, flags, short phase labels, allowed routes and modes, and available motion, planning, token, command and outcome fields. It drops the original job payloads, paths, raw error and failure messages, prompts, generated text, images and process output. Coordinates, timing, action arrays and repeated-job relationships remain visible. Treat this as a filtered research dataset. It does not contain enough information to reset the original scenes or replay all model interactions.

With a trusted local copy of the original development JSON tree, the following command creates a separate export in a **new** directory. The released logs alone cannot regenerate the original inputs. Preserve the input directory ordering for stable aliases and review any new export before sharing.

```sh
python3 -IBS scripts/export_development.py "$SOURCE_JSON_TREE" "$NEW_EXPORT_DIR"
```

The exporter generates the shards, index and data manifest. The bundled checker expects this exact snapshot's dimensions. A different set of runs needs its own independently reviewed counts.
