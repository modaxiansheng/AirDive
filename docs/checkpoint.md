# AirDive benchmark checkpoint

19 December 2026 · [Compare seven runs](https://modaxiansheng.github.io/AirDive/#checkpoint) · [Download CSVs](../results/checkpoint)

Success means the simulator returned a positive native outcome. Each row below refers to one fixed protocol. We report technical exceptions and expert rejections separately. Empty time fields mean the event was not observed or could not be timed. P95 uses linear interpolation over trials with a measured event. First motion is a 1 mm displacement from the settled starting position. It may clear a camera view. For task progress, we require a 1 mm reduction in distance to an active task waypoint after excluding holds and view clearance.

## Goals and versions

The experiment goals are 92% success and at most 100 ms first-motion P95 on Base, 80% success on PRO and 75% on stratified Plus. The other suites have coverage targets only. We did not train or fine-tune weights. Engineers examined benchmark failures during controller development. Consequently the scores do not establish zero-shot generalization to unseen tasks.

| Controller and input set | Native successes | First-motion P95 | No measured motion | Interpretation |
|---|---:|---:|---:|---|
| [Base, original](base.md) | 1,843/2,000 | 408.07 ms | 17 | Success goal only |
| [Base, pose](../results/checkpoint/base-pose.csv) | 1,844/2,000 | 73.36 ms | 1 | Both goals met |
| [Base, joint](base-comparison.md) | 1,905/2,000 | 101.83 ms | 0 | Success goal met, latency above goal |
| [Base, joint pilot](../results/checkpoint/base-joint-pilot.csv) | 190/200 | 101.70 ms | 0 | Included in the 2,000 Joint trials |
| [PRO, original](pro.md) | 6,082/8,000 | 686.61 ms | 501 | Full roster below 80% |
| [PRO, joint](../results/checkpoint/pro-joint.csv) | 6,483/8,000 | 422.46 ms | 195 | Full roster, success goal met |
| [Plus, Q4 first panel](../results/checkpoint/plus-panels.csv) | 227/280 | 795.72 ms | 14 | Development panel |
| [Plus, Q4 second panel](../results/checkpoint/plus-panels.csv) | 223/280 | 864.30 ms | 22 | New IDs, 240 shared source states |
| [Plus, Joint](../results/plus-completion.md) | 164/280 | 444.88 / 592.20 ms | 39 | Initial 151/262 and continuation 13/18 on separate GPUs |
| [Plus, recovery](../results/checkpoint/plus-recovery.csv) | 66/93 | 418.13 ms | 7 | Stopped, partial development prefix |

A single frozen controller has yet to meet all goals. The [pose and joint runners](joint-libero.md) use Qwen3.5-4B text ranking. [Plus Q4](plus-panels.md) uses a local Qwen3-VL-4B quantization for a language fallback when initial dispatch has made no progress. The fallback fired on 25 first-panel and 31 second-panel inputs. The joint Plus run used Qwen3.5-4B with a separate ranking service. These are different timing paths. See [model sources and file checks](models.md).

### Base and PRO under matched inputs

[Joint on the full Base roster](base-comparison.md) recovered 65 original failures and lost 3 original successes. The net increase of 62 came from three tasks. On Joint, 1,805 episodes moved within 100 ms and succeeded. Requiring task progress within 100 ms gives 1,165. The 20 s success counts are 1,905 by final simulator feedback, 1,904 by the whole episode including reset, and 1,893 when charging model startup to each worker’s first episode.

The pose run combines 200 development trials and 1,800 extension trials. Against the original records it recovered four cases and lost three. The fraction moving within 100 ms and ultimately succeeding rose from 1,624 to 1,803 of 2,000. On the pose controller 1,168 trials progressed toward a task waypoint within 100 ms and succeeded. Counting missing motion as infinitely late also yields 73.36 ms at rank 1,900.

For PRO we paired all 8,000 inputs by ID, seed, instruction, settled state and step budget. We observed no missing outcomes, technical exceptions or input mismatches. The original run did not retain all raw images, so these checks do not establish pixel equality. The 800 pilot trials and the earlier 5,600-trial interim analysis are already included. All 50 initial states per task and change are represented.

[Explore these trials](https://modaxiansheng.github.io/AirDive/#pro-run) · [Original protocol](pro.md) · [Paired records](../results/checkpoint/pro-joint.csv)

| Change | Original | Joint | Joint rate | Recovered | Lost | Joint motion P95 |
|---|---:|---:|---:|---:|---:|---:|
| Language | 1,833 | 1,910 | 95.50% | 78 | 1 | 107.79 ms |
| Object | 1,206 | 1,401 | 70.05% | 195 | 0 | 460.52 ms |
| Swap | 1,513 | 1,546 | 77.30% | 35 | 2 | 765.32 ms |
| Task | 1,530 | 1,626 | 81.30% | 96 | 0 | 332.22 ms |
| **All** | **6,082** | **6,483** | **81.04%** | **404** | **3** | **422.46 ms** |

Each change covers 2,000 trials. The net gain was 401 trials, or 5.0125 percentage points. Only seven of the 40 tasks improved on balance. The other 33 had the same number of successes. Long 03, Goal 05 and Goal 03 together accounted for 264 of the 401 net gains. Object 07 recovered two language trials and lost two swap trials. This concentration limits what the aggregate gain tells us about transfer.

### How quickly did useful action begin?

The joint run moved within 100 ms and eventually succeeded on 5,592/8,000 inputs, up from 5,069. Only 3,372/8,000 reached the stricter task-progress threshold within 100 ms and succeeded. View clearance can start early and still delay the task. The first task command had a P95 of 1,463.09 ms. Task progress had a P95 of 1,528.77 ms among 7,587 trials with a measured event. Of the 413 without progress, 195 had no motion and 218 moved without measured progress. Another 1,104 failures occurred despite measured progress. Treating missing events as infinitely late puts first motion at 453.83 ms at rank 7,600 and leaves task-progress P95 unbounded.

| Joint trial group | Success | First motion P95 | Progress P95 | Request P95 | Episode median / P95 | Successful by 20 s |
|---|---:|---:|---:|---:|---:|---:|
| First in each shard and stage | 13/14 | 730.62 ms | 1,456.45 ms | 41,048.44 ms | 37.90 / 56.52 s | 6/14 |
| Subsequent trials | 6,470/7,986 | 422.37 ms | 1,528.70 ms | 60.66 ms | 9.46 / 18.22 s | 6,417/7,986 |
| All | 6,483/8,000 | 422.46 ms | 1,528.77 ms | 61.21 ms | 9.46 / 18.25 s | 6,423/8,000 |

The 20 s budget here uses full episode time, including reset and any remaining wait for model output. Service startup is separate, with a median of 12.00 s and a P95 of 12.48 s over 14 launches. All trials queried the frozen model. Ranking informed dispatch in 857 trials. This subset contains harder cases, so comparing its success rate with all other trials would confound routing with task difficulty.

## Where the controller struggles

- **[LIBERO-90](../results/checkpoint/libero-90.csv)** scored 1,341/4,500 over 90 tasks with 50 initial states each. In 527 trials there were zero steps and in 2,006 only hold steps. Physical drift can cross the 1 mm threshold during a hold.
- **[RoboTwin 2.0 randomized](../results/checkpoint/robotwin-random.csv)** scored 39/225 valid episodes after 329 candidates. There were 50 expert rejections, 46 setup exceptions, five action exceptions and three index exceptions. Only 37 of 50 tasks reached five valid outcomes. The denominator is incomplete and uneven.
- **[RoboCasa365 Target50](../results/checkpoint/robocasa-target50.csv)** scored 0/250. The internal target-kitchen groups contained 90 seen atomic, 80 seen composite and 80 unseen composite attempts. Later single-task development trials are excluded.
- **[RoboDojo](../results/dojo-extensions.md)** has 214 successes, 3,726 failures, 31 technical exceptions and 2,329 pending inputs. The pooled rate is 5.43% over scored inputs. Seven of 54 configurations are complete. Ordinary block stacking reached 57/75, while two bowl configurations scored 0/150 combined. Randomized block stacking reached 4/75. The two number arrangement configurations had no successes in 150 scored trials. The [number-card development study](dojo-number.md) scored 132/150 with a separate controller. We keep [card recognition checks](dojo-card-review.md) and the [sorting experiments](https://modaxiansheng.github.io/AirDive/carry.html) separate.

The main RoboDojo sweep, randomized RoboTwin series and Plus recovery prefix remain paused. Partial scores can be biased by task order. The [original Plus log](../results/checkpoint/plus-joint.csv) preserves the interruption on trial 263. Each input contributes one native outcome to the completed Joint panel. Across the same 280 inputs as the first Q4 panel, Joint gained two successes and lost 65. These inputs were used during development.

## Carton position test

In a small development test we ran three branches on six existing PRO object-change initial states. They shared a recorded routing reply for the identical instruction, with zero neutral hold steps. Branch A ran the joint controller. Branch B selected the nearer of two geometrically valid packages after the original controller abstained. Branch C queried a frozen local Qwen3-VL-4B Q4 model twice with reversed crop order, accepting only agreement on the same physical item. Only C ran the live image queries. The two additional control inputs produced identical actions and feedback in A and C.

| Layout | A · original | B · nearest | C · read both orders |
|---|---:|---:|---:|
| Six original layouts | 0/6 | 6/6 | 6/6 |
| The same six with carton positions exchanged | 0/6 | 0/6 | 6/6 |

The intervention exchanged only the horizontal centers of the milk and juice cartons in a private copy of the initial state, before the usual ten settling steps. The instruction, native goal, score, horizon and observations remained governed by the simulator. The policy received no ground-truth locations. None of these 40 runs contributes to a benchmark score. The 12 position comparisons reuse six layouts.

Median selection time over the 12 scenes was 101.45 ms for B and 7,100.70 ms for C. These CPU times include candidate generation and, for C, two uncached one-token predictions. They do not measure first-motion latency. The result motivates a selective visual fallback. It provides no evidence of end-to-end acceleration.

[Decision code](../airdive_joint/carton.py) · [40 records](../results/checkpoint/carton-diagnostic.csv). The rows include branch order, timing, indices of the selected packages and record hashes. The original selector preview was rejected before evaluation because it queried the same scene twice using different hand poses. All branches were restarted after restricting the new decision to actual execution.

### Follow-up with Qwen3.5-4B

A [second position test](crop-study.md) uses a different set of six layouts, two orders in a single model batch and a compact crop protocol. See the [native outcomes](../results/checkpoint/crop-trials.csv) and the [separate request study](../results/checkpoint/crop-requests.csv). Both tests are development diagnostics.

## Check the release

Run from the source checkout. The report checks row counts, outcomes, latency quantiles, old-versus-new joins, paused runs, coverage, diagnostic pairs, CSV hashes and the static page payload. It needs neither simulators nor model weights.

```sh
python -m scripts.checkpoint_report
python -m scripts.verify_plus_completion
python -m scripts.verify_dojo_extensions
python -m scripts.crop_report
python -m scripts.number_report
python -m scripts.pro_pairs
python -m scripts.plus_panels
python -m pytest -q tests/test_checkpoint.py
```

The tables contain the fields needed for the published counts. Trial IDs join the existing reference tables where available. Small timing values are rounded to five decimal places. The release excludes private simulator archives, raw camera dumps and model weights. The original RoboDojo table gives configuration totals. The extension adds nine individual rows. The packaged runners provide additional telemetry, so reproductions should record timing again on the target hardware.
