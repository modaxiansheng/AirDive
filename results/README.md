# AirDive results and audit guide

**[Final results, December 2026](final/README.md)** give the current scores on seven benchmarks. The tables below preserve earlier runs and audits.

Choose the record set for the question you want to answer. The same starts can appear in a pilot, a completed run, a paired comparison and a timing analysis. Keep each protocol's denominator separate.

## Recompute reported scores

Run these commands from the repository root. They use only the Python standard library and local records. Python 3.10 or newer supports both the checks below and the diagnostic modules later on this page.

```sh
python3 -IBS scripts/reproduce_scores.py
python3 -IBS scripts/reproduce_scores.py --json
python3 -IBS results/development-logs/check.py
python3 -IBS results/robodojo-snapshot/check.py
```

The [score audit](../docs/reproduce-scores.md) checks nine input tables, record identities, coverage and paired changes. If the [technical report archive](../docs/paper/AirDive-TR-sources.zip) is available, it also checks the archive manifest, report totals, development panels, camera diagnostic and external comparison tables. Use `--report docs/paper/AirDive-TR-sources.zip` to require that cross-check. The two snapshot checkers separately validate the public event logs and RoboDojo coverage.

## Which tables support each result?

| Protocol | Records | Denominator and interpretation |
|---|---|---|
| LIBERO Base | [Matched controllers](base-paired.csv), [Joint and Replay](base-replay.csv) | Joint 1,905/2,000. Replay 1,906/2,000. The 4,000 Replay table rows cover two conditions on the same 2,000 starts. |
| LIBERO-PRO | [Joint and Original](checkpoint/pro-joint.csv) | Joint 6,483/8,000 across four perturbations. Each axis contains 2,000 starts. |
| LIBERO-Plus | [Completed Joint run](plus-completion.csv), [Q4 panels](checkpoint/plus-panels.csv), [continuation notes](plus-completion.md) | Joint 164/280 against first-panel Q4 227/280. Second-panel Q4 223/280 uses different IDs with some shared source states. |
| LIBERO-90 | [Historical trials](checkpoint/libero-90.csv) | 1,341/4,500 with 262 interrupted trials retained. |
| RoboTwin 2.0 | [Randomized candidates](checkpoint/robotwin-random.csv), [protocol](../docs/robotwin.md) | 39/225 scored from 329 candidates. Report 50 expert rejections and 54 technical exceptions separately. The clean single-seed aggregate in the report is a different experiment. |
| RoboCasa365 | [Target50](checkpoint/robocasa-target50.csv) | 0/250 across 50 tasks. Keep feedback and extra pilots separate. |
| Gym ALOHA, robosuite, dm_control and earlier pilots | [Episode ledger](episodes.csv), [historical summaries](AirDive-results.csv) | The 492-row ledger includes prior benchmark samples. dm_control uses mean reward. Summary rows include overlapping subsets and backend breakdowns. |
| RoboDojo fixed programs | [Scheduled slots and capability audit](robodojo-snapshot/README.md) | 3,844 successes among 6,182 verified outcomes, with 118 of 6,300 unresolved. Counting those as failures, the [five-capability score](final/README.md) is 62.29%. Supplemental attempts receive zero original credit. |
| Cross-benchmark development | [Event index and field guide](development-logs/README.md) | 2,293 records, 81 batches and 1,133 job definitions. Repeated jobs and mixed diagnostics preclude pooling. |

For timing, retain the unit in each column name. Missing measurements stay missing. First motion may clear the camera view. The [motion definition](../docs/motion.md) and [Joint protocol](../docs/joint-libero.md) distinguish displacement from progress toward a task waypoint. Counts requiring motion within 100 ms and eventual success give no credit for missing motion.

## Historical records and diagnostics

The following modules run from the repository root as `python3 -B -m scripts.MODULE`. Use the listed module name in place of `MODULE`. Keep the full checkout because several checks also compare published chart data.

| Study | Files and interpretation | Modules |
|---|---|---|
| Earlier pilots | [episodes.csv](episodes.csv) and [AirDive-results.csv](AirDive-results.csv) | `report --check` |
| Original Base and timing controls | [2,000 trials](base-2000.csv), [200 matched waits](base-wait-200.csv), [motion pairs](base-motion.csv), [replay](base-replay.csv) | `base_report`, `check_motion_pairs`, `check_base_replay` |
| Original PRO | [Language](pro-lan.csv), [object](pro-object.csv), [swap](pro-swap.csv), [task](pro-task.csv) | `pro_report` |
| Plus panels and completion | [First panel](plus-280.csv), [completion](plus-completion.csv), [panel design](../docs/plus-panels.md) | `plus_report`, `verify_plus_completion` |
| Earlier checkpoint | [Checkpoint tables](checkpoint/), [protocols and dates](../docs/checkpoint.md). Includes [Base pose](checkpoint/base-pose.csv) and [Joint pilot](checkpoint/base-joint-pilot.csv), partial [Plus Joint](checkpoint/plus-joint.csv) and [recovery](checkpoint/plus-recovery.csv), [carton diagnostic](checkpoint/carton-diagnostic.csv) and [earlier RoboDojo counts](checkpoint/robodojo-by-config.csv). The Base Joint pilot is included in the full run. | `checkpoint_report` |
| Crop and number-card development | [Requests](checkpoint/crop-requests.csv), [trials](checkpoint/crop-trials.csv), [number cards](checkpoint/dojo-number.csv) | `crop_report`, `number_report` |
| Controls and dispatch | [Controls](paired-controls.json), [ranking](paired-ranking.json), [timing](paired-timing.json), [first action](first-action-abba.csv), [hold recheck](hold-recheck.csv) | `verify_controls`, `verify_ranking`, `verify_action_abba`, `verify_hold_recheck` |
| View reuse | [Initial pairs](frame-reuse.csv), [repeat](frame-repeat.csv), [combined](frame-combined.csv), [coverage](frame-coverage.csv) ([notes](frame-coverage.md)), [extensions](frame-extensions.csv) ([notes](frame-extensions.md)) | `verify_frame_reuse`, `verify_frame_repeat`, `verify_frame_combined`, `verify_frame_coverage`, `verify_frame_extensions` |
| RoboDojo development | [Stack recovery](stack-recovery.csv), [extensions](dojo-extensions.csv) ([notes](dojo-extensions.md)), [study history](../docs/benchmark-history.md) | `verify_stack_recovery`, `verify_dojo_extensions` |

Additional diagnostics include the [bowl pairs](bowl-pairs.csv), [bowl repeat](bowl-reproduction.csv), [paced reuse](paced-reuse.csv), [carry motion](carry-motion.csv), [carry runs](carry-runs.csv) and [visibility](carry-visibility.csv). The Lean development tables cover [pilot tasks](lean-pilot.csv), [geometry](lean-geometry.csv), [number cards](lean-number-pilot.csv) and [swaps](lean-swap.csv). These selected cases support mechanism analysis and do not extend benchmark totals.

## Release boundaries

The [development log guide](development-logs/README.md) describes the field allowlist, local aliases and retained action data. The [RoboDojo audit](robodojo-snapshot/README.md) reports original wins by capability. Its slot coverage table cannot recover per-slot original success labels. Other benchmark tables retain public task, condition, seed and episode identifiers where needed for matching. IDs are specific to each study unless its protocol explicitly documents a join.

Offline checks reproduce the arithmetic on the released records. They cannot independently rejudge a simulator outcome, recover private receipts or reconstruct missing frames. For new trials, follow the [simulator transfer guide](../docs/simulator-transfer.md) and [model verification guide](../docs/models.md). Keep new outputs in a separate directory and record hardware, software versions and the exact controller used.

## Live transfer diagnostics

[Three CPU episodes](transfer/episodes.csv) and the [459 native feedback steps](transfer/feedback.csv) were collected in a newly provisioned simulator. Each record includes a zero benchmark credit. Two histories succeeded and one failed. Read [the setup and differences](../docs/transfer.md) before comparing runs. From this directory, run `sha256sum -c SHA256SUMS` to verify the released results.
