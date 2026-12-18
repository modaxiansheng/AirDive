# AirDive benchmark checkpoint

18 December 2026 · [Compare seven runs](https://modaxiansheng.github.io/AirDive/#checkpoint) · [Download CSVs](../results/checkpoint)

Success means the simulator returned a positive native outcome. Each row below refers to one fixed protocol. We report technical exceptions and expert rejections separately. Empty time fields mean the event was not observed or could not be timed. P95 uses linear interpolation over trials with a measured event. First motion is a 1 mm displacement from the settled starting position. It may clear a camera view. For task progress, we require a 1 mm reduction in distance to an active task waypoint after excluding holds and view clearance.

## Goals and versions

The experiment goals are 92% success and at most 100 ms first-motion P95 on Base, 80% success on PRO and 75% on stratified Plus. The other suites have coverage targets only. We did not train or fine-tune weights. Engineers examined benchmark failures during controller development. Consequently the scores do not establish zero-shot generalization to unseen tasks.

| Controller and input set | Native successes | First-motion P95 | No measured motion | Interpretation |
|---|---:|---:|---:|---|
| [Base, original](base.md) | 1,843/2,000 | 408.07 ms | 17 | Success goal only |
| [Base, pose](../results/checkpoint/base-pose.csv) | 1,844/2,000 | 73.36 ms | 1 | Both goals met |
| [Base, joint pilot](../results/checkpoint/base-joint-pilot.csv) | 190/200 | 101.70 ms | 0 | Pilot, above latency goal |
| [PRO, original](pro.md) | 6,082/8,000 | 686.61 ms | 501 | Full roster below 80% |
| [PRO, joint](../results/checkpoint/pro-joint.csv) | 4,544/5,600 | 423.76 ms | 139 | Intermediate, 2,400 states outside the snapshot |
| [Plus, Q4 first panel](../results/checkpoint/plus-panels.csv) | 227/280 | 795.72 ms | 14 | Development panel |
| [Plus, Q4 second panel](../results/checkpoint/plus-panels.csv) | 223/280 | 864.30 ms | 22 | New IDs, 240 shared source states |
| [Plus, joint](../results/checkpoint/plus-joint.csv) | 151/262 | 444.88 ms | 36 | Stopped, one technical error and 17 unrun |
| [Plus, recovery](../results/checkpoint/plus-recovery.csv) | 66/93 | 418.13 ms | 7 | Stopped, partial development prefix |

A single frozen controller has yet to meet all goals. The [pose and joint runners](joint-libero.md) use Qwen3.5-4B text ranking. [Plus Q4](plus-panels.md) uses a local Qwen3-VL-4B quantization for a language fallback when initial dispatch has made no progress. The fallback fired on 25 first-panel and 31 second-panel inputs. The joint Plus run used Qwen3.5-4B with a separate ranking service. These are different timing paths. See [model sources and file checks](models.md).

### Base and PRO under matched inputs

The pose run combines 200 development trials and 1,800 extension trials. Against the original records it recovered four cases and lost three. The fraction moving within 100 ms and ultimately succeeding rose from 1,624 to 1,803 of 2,000. On the pose controller 1,168 trials progressed toward a task waypoint within 100 ms and succeeded. Counting missing motion as infinitely late also yields 73.36 ms at rank 1,900.

For PRO we used states 0–34 for each of 40 tasks under each change. The 800 pilot trials are already inside the 5,600. We matched IDs, seed, instruction, settled state and step budget. The original controller scored 4,259/5,600 on that subset. The joint controller gained 287 and lost two. Seven tasks improved on net, 32 were unchanged and one declined. A total of 289 trials lacked measured task progress. The 100 ms success counts were 3,913 for movement and 2,356 for progress. A task-progress P95 over all trials is therefore unavailable.

| PRO change | Success | Rate |
|---|---:|---:|
| Language | 1,340/1,400 | 95.71% |
| Object | 988/1,400 | 70.57% |
| Swap | 1,079/1,400 | 77.07% |
| Task | 1,137/1,400 | 81.21% |

## Where the controller struggles

- **[LIBERO-90](../results/checkpoint/libero-90.csv)** scored 1,341/4,500 over 90 tasks with 50 initial states each. In 527 trials there were zero steps and in 2,006 only hold steps. Physical drift can cross the 1 mm threshold during a hold.
- **[RoboTwin 2.0 randomized](../results/checkpoint/robotwin-random.csv)** scored 39/225 valid episodes after 329 candidates. There were 50 expert rejections, 46 setup exceptions, five action exceptions and three index exceptions. Only 37 of 50 tasks reached five valid outcomes. The denominator is incomplete and uneven.
- **[RoboCasa365 Target50](../results/checkpoint/robocasa-target50.csv)** scored 0/250. The internal target-kitchen groups contained 90 seen atomic, 80 seen composite and 80 unseen composite attempts. Later single-task development trials are excluded.
- **[RoboDojo](../results/checkpoint/robodojo-by-config.csv)** stopped with 210 successes and 3,714 failures, 31 technical exceptions and 2,345 pending inputs. Success on scored trials was 5.35%. Averaging the 54 configuration rates gives 3.98%. Neither is a final benchmark score. Pickup, ordinary block stacking and language-guided block stacking account for 205 successes. We keep [card recognition checks](dojo-card-review.md) separate from the full run.

We stopped the low-performing RoboDojo sweep, RoboTwin additions and the two incomplete Plus development runs. Partial scores can be biased by task order. They cannot establish a final ranking. The homepage displays the designated run for each dataset and keeps earlier full runs accessible below.

## Carton position test

In a small development test we ran three branches on six existing PRO object-change initial states. They shared a recorded routing reply for the identical instruction, with zero neutral hold steps. Branch A ran the joint controller. Branch B selected the nearer of two geometrically valid packages after the original controller abstained. Branch C queried a frozen local Qwen3-VL-4B Q4 model twice with reversed crop order, accepting only agreement on the same physical item. Only C ran the live image queries. The two additional control inputs produced identical actions and feedback in A and C.

| Layout | A · original | B · nearest | C · read both orders |
|---|---:|---:|---:|
| Six original layouts | 0/6 | 6/6 | 6/6 |
| The same six with carton positions exchanged | 0/6 | 0/6 | 6/6 |

The intervention exchanged only the horizontal centers of the milk and juice cartons in a private copy of the initial state, before the usual ten settling steps. The instruction, native goal, score, horizon and observations remained governed by the simulator. The policy received no ground-truth locations. None of these 40 runs contributes to a benchmark score. The 12 position comparisons reuse six layouts.

Median selection time over the 12 scenes was 101.45 ms for B and 7,100.70 ms for C. These CPU times include candidate generation and, for C, two uncached one-token predictions. They do not measure first-motion latency. The result motivates a selective visual fallback. It provides no evidence of end-to-end acceleration.

[Decision code](../airdive_joint/carton.py) · [40 records](../results/checkpoint/carton-diagnostic.csv). The rows include branch order, timing, indices of the selected packages and record hashes. The original selector preview was rejected before evaluation because it queried the same scene twice using different hand poses. All branches were restarted after restricting the new decision to actual execution.

## Check the release

Run from the source checkout. The report checks row counts, outcomes, latency quantiles, old-versus-new joins, paused runs, coverage, diagnostic pairs, CSV hashes and the static page payload. It needs neither simulators nor model weights.

```sh
python -m scripts.checkpoint_report
python -m scripts.plus_panels
python -m pytest -q tests/test_checkpoint.py
```

The tables contain the fields needed for the published counts. Trial IDs join the existing reference tables where available. Small timing values are rounded to five decimal places. The release excludes private simulator archives, raw camera dumps and model weights. RoboDojo is supplied at configuration level. The packaged runners provide additional telemetry, so reproductions should record timing again on the target hardware.
