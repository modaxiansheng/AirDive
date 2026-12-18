# LIBERO-PRO · original run · 8,000 trials

See the [paired joint evaluation](checkpoint.md#base-and-pro-under-matched-inputs) for the follow-up on the same inputs. Select Original in the explorer to view this run.

[Explore the 160 combinations](https://modaxiansheng.github.io/AirDive/#pro-run) · [Verify the records](../scripts/pro_report.py) · [Rebuild the schedule](../scripts/base_schedule.py)

The frozen controller solved **6,082 of 8,000 trials (76.025%)**. Language changes preserved the highest success rate. Object changes cost the most successes, and the swap axis had the longest first-motion tail.

| Change · trial data | Solved / trials | Success | No motion | First motion P95 | Moved by 100 ms and solved | Solved within 20 s |
|---|---:|---:|---:|---:|---:|---:|
| [Language](../results/pro-lan.csv) | 1,833 / 2,000 | 91.65% | 20 | 412.39 ms | 1,610 | 1,833 |
| [Object](../results/pro-object.csv) | 1,206 / 2,000 | 60.30% | 274 | 868.97 ms | 822 | 1,206 |
| [Swap](../results/pro-swap.csv) | 1,513 / 2,000 | 75.65% | 105 | 1,018.24 ms | 1,228 | 1,455 |
| [Task](../results/pro-task.csv) | 1,530 / 2,000 | 76.50% | 102 | 427.58 ms | 1,409 | 1,530 |
| All | 6,082 / 8,000 | 76.025% | 501 | 686.61 ms | 5,069 | 6,024 |

## What failed

Each combination covers one task under one change, from 50 initial states. Of 160 combinations, 77 succeeded every time and 27 failed every time. Those 27 groups account for **1,350 of 1,918 failures**. The remaining 56 groups contain both outcomes. In nine entire groups the controller issued no motion segment.

The first-motion measure can give credit for clearing the view. **769 trials had no task segment after excluding camera clearance**. In 501 of those trials the hand never moved 1 mm. In the other 268 it crossed that threshold without starting a task segment. The explorer separates these counts.

The controller requested a ranking in each trial. Language and RGB-D rules resolved 6,984 cases directly, with 6,002 successes. The remaining 1,016 cases went to the ranker, with 80 successes. This routing puts unresolved cases in the second group. The difference between the groups cannot establish the effect of using a model. That requires a paired intervention.

## Scope and clocks

We used the four PRO axes in the local LIBERO-PRO revision documented in the [Base environment](base.md#rebuild-the-gpu-schedule). Spatial, Object, Goal and Long each supply ten tasks per axis. The task indices and initial states start at zero. Every combination uses states 0–49 with seed 2026. The simulator supplied all 8,000 outcomes within budgets of 220, 280, 300 and 520 steps respectively. Every table retains the failures. No job was missing or duplicated.

The run used a frozen Qwen3.5-4B text ranker, seven A800 SXM GPUs, Mesa software rendering, RGB-D observations with optional overhead views, a transfer skill registry and a 20 Hz control cap. The controller uses hand-written skills and language rules. Developers examined examples from this benchmark. Zero additional training does not establish generalization to unseen tasks. Camera access, action budgets and timing boundaries matter for comparisons.

- First motion starts after reset and settling. The clock stops at the first returned step showing at least 1 mm of hand displacement from the initial pose. Drift and camera clearance count. Linear interpolation uses all 7,499 measured times, including failures. Empty values stay out of latency quantiles. All 8,000 trials count toward the two success thresholds.
- First nonclearing segment measures when the controller starts a segment other than camera clearance. Its P95 was 1,380.56 ms on 7,231 trials. This timestamp alone cannot certify progress toward the requested object.
- Episode time includes reset, control and waiting for the model. Median time was 9.53 s and P95 was 18.32 s. Model service startup is separate. Its median across 14 launches was 11.43 s. First-motion P95 was 675.46 ms on 14 first trials and 686.59 ms on the remaining measured trials. The two groups contain different jobs.

## Reproduce the audit

Use Python 3.10 or later at the repository root. These commands use only the standard library and the published files.

```bash
python -m scripts.pro_report
python -m scripts.base_schedule --stage pro800 --shard 0
python -m scripts.base_schedule --stage pro7200 --shard 6
```

The audit checks all four file digests, job IDs, budgets, timing constraints, the public controller signature, the 14 manifests and the interactive page data. The combined SHA-256 of the manifests in stage and shard order is `f85b7bacfe98d4ee0a0ffa14d6067f725077def3bfd1e125931edc318cf64099`. Each CSV includes instruction, state and record digests. The tables omit benchmark assets, instructions, images, machine paths and raw simulator states. These checks reproduce the arithmetic. Independent verification of physical outcomes requires a simulator run.

The schedule runs states 8–12 in stage `pro800` and all other states in `pro7200`. To replay in the simulator, follow the [Base environment and launch steps](base.md#rebuild-the-gpu-schedule) using local PRO assets. Choose one allocated GPU and a new output directory per shard.

```bash
python -m scripts.base_schedule --stage pro800 --shard 0 --run \
  --device 0 --python /path/to/model-env/bin/python \
  --weights /path/to/Qwen3.5-4B --output runs/pro800-00
```

For the complete schedule run both stages for shards 0–6. The public and recorded source signatures differ for the reasons documented under [source provenance](base.md#source-provenance). Both PRO stages used overlap dispatch. This run is separate from the earlier CPU pilot, the Base wait control and the Plus sample.
