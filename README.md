[![AirDive. Training-free robot manipulation with frozen models and RGB-D feedback.](docs/cover.webp)](https://modaxiansheng.github.io/AirDive/)

<p align="center">
  <b><a href="https://modaxiansheng.github.io/AirDive/">Interactive project page ↗</a></b>
  &nbsp; · &nbsp; <a href="docs/setup.md">Setup</a>
  &nbsp; · &nbsp; <a href="docs/models.md">Frozen models</a>
  &nbsp; · &nbsp; <a href="docs/architecture.md">Method</a>
  &nbsp; · &nbsp; <a href="docs/evaluation.md">Evaluation</a>
  &nbsp; · &nbsp; <a href="docs/base.md">Base results</a>
  &nbsp; · &nbsp; <a href="docs/pro.md">PRO results</a>
</p>

## AirDive

**How much can a robot do before its model replies?** AirDive uses calibrated RGB-D to estimate a reachable point while a frozen model processes the instruction. The gripper can approach with open fingers, then check the plan before contact. When the scene is ambiguous, the controller can wait.

[**Inspect all 2,000 Base starts**](https://modaxiansheng.github.io/AirDive/replay.html) · On the same inputs in separate sessions, the updated controller succeeded on **1,906/2,000**. First-motion P95 fell from **101.83 to 74.72 ms**. Task progress P95 rose from **1.52 to 1.54 s**. [Reproduce the schedule and metrics](docs/replay.md).

[**Explore first motion and task progress**](https://modaxiansheng.github.io/AirDive/motion.html) · On 200 paired development starts across all 40 Base tasks, both policies solved the same 189. First-motion P95 fell from 101.86 to 75.85 ms. Task-progress P95 stayed near 1.54 s. [Protocol and CSV](docs/motion.md)

## Seven benchmarks · 19 December 2026

**The earlier Joint controller succeeded on 1,905/2,000 Base trials and 6,483/8,000 PRO trials.** Its Base first-motion P95 was 101.83 ms, 1.83 ms above the goal. In 1,805 trials it moved within 100 ms and eventually succeeded. Requiring progress toward the task waypoint instead gives 1,165 successes. Moving to clear a camera can explain part of the difference.

[Explore all three Base controllers](https://modaxiansheng.github.io/AirDive/#base-compare) · [2,000 paired inputs](results/base-paired.csv) · [Timing definitions](docs/base-comparison.md)

| Benchmark | Run | Success | Scope and decision |
|---|---|---:|---|
| [LIBERO Base](docs/joint-libero.md) | Joint | **95.25%** · 1,905/2,000 | 65 gains, 3 regressions against the original. First-motion P95 of 101.83 ms |
| [LIBERO-Plus](docs/plus-panels.md) | Q4 development / second panel | **81.07%** · 227/280 and **79.64%** · 223/280 | Both stratified panels clear 75%. They share 240 source states |
| [LIBERO-PRO](results/checkpoint/pro-joint.csv) | Joint | **81.04%** · 6,483/8,000 | Full roster above 80%. First-motion P95 fell from 686.61 to 422.46 ms |
| [LIBERO-90](results/checkpoint/libero-90.csv) | Full roster | 29.80% · 1,341/4,500 | 2,517 trials without measured motion |
| [RoboTwin 2.0](results/checkpoint/robotwin-random.csv) | Randomized | 17.33% · 39/225 | Stopped after screening 329 candidates. Target was 250 valid outcomes |
| [RoboCasa365](results/checkpoint/robocasa-target50.csv) | Target50 | 0.00% · 0/250 | Internal target kitchens, five seeds per task |
| [RoboDojo](results/dojo-extensions.md) | Four rounds | 5.43% · 214/3,940 | Partial results. Seven of 54 configurations complete, 31 technical errors, 2,329 pending |

[Inspect all 8,000 PRO pairs](https://modaxiansheng.github.io/AirDive/#pro-run). The joint controller recovered 404 failures and lost three original successes. Seven of 40 tasks improved on balance. Object changes still account for 599 failures. Of the 6,483 successes, 5,592 moved within 100 ms and 3,372 progressed toward a task waypoint within that time.

The earlier Pose version reached 1,844/2,000 with a faster 73.36 ms first-motion P95. On [the same 280 Plus inputs](results/plus-completion.md) as the first Q4 panel, Joint scored **164/280 (58.57%)**. It gained two successes and lost 65. **No single version has cleared all three goals.** The last four benchmarks have no preset success threshold.

[Interactive results](https://modaxiansheng.github.io/AirDive/#checkpoint) · [Protocols, paired tests and limitations](docs/checkpoint.md) · [Download the tables](results/checkpoint) · [Model files and hashes](docs/models.md)

An [experimental PyRUA-Lean integration](docs/lean-rgbd.md) tracks objects through occlusion in RoboDojo and checks measured gripper feedback after each lift. It is separate from the benchmark tables.

### What happens when the target changes position?

On six carton layouts, both proximity and a frozen visual model succeeded six times. After exchanging the carton positions in simulation, proximity succeeded **0/6** and the order-checked model succeeded **6/6**. The model paid for that robustness with a median selection time of 7.10 s on CPU. This [small diagnostic](docs/checkpoint.md#carton-position-test) is separate from benchmark scores.

A [second study on six other layouts](docs/crop-study.md) kept the image model fixed at Qwen3.5-4B. We sent native crops before resizing and verified the reconstructed pixels. In 11 warm simulator pairs, the arm progressed toward the correct carton earlier in every case. First physical motion did not improve. [Explore the timing data](https://modaxiansheng.github.io/AirDive/#crop-timing).

### Development result on number cards

The optional [action receipt controller](docs/dojo-receipts.md) records stalled approaches and suspected empty grasps. It has passed unit tests. Its effect on success is unmeasured.

A [dedicated RoboDojo controller](docs/dojo-number.md) achieved 132/150 native successes on one task. All 132 came from the RGB-D count rule. None passed the additional local joint-space return check. The aggregate above excludes these development trials.

[Inspect the RoboDojo handoff controller](docs/stack-recovery.md). On six previously observed random layouts, single-frame consensus solved 2/6 and a stored tower reference solved 3/6. The initial RGB renders differed, and neither version returned home on its successful trials. These are development results.

[Replay all six follow-up layouts](https://modaxiansheng.github.io/AirDive/stack.html). The controller solved **2/6**. The viewer includes each decision, every measured gripper position and a download of the traces. These layouts were held out from this revision but had appeared in earlier experiments.

[Replay two RoboDojo sorting attempts](https://modaxiansheng.github.io/AirDive/carry.html) across 267 recorded control steps. A change in wrist orientation brought the gripper closer to its transport waypoint. Both attempts failed the native task. In a [third attempt](https://modaxiansheng.github.io/AirDive/carry.html#follow-up), the arm cleared the bin and returned home. Depth observations supported one transfer. The task still scored zero.

[Inspect two more attempts at step 159](https://modaxiansheng.github.io/AirDive/carry.html#wrist). In one previously seen scene, keeping the wrist orientation near the target shortened the second carry from 36 to 19 steps. Endpoint error fell from 9.59 to 0.98 mm. **Both runs scored 15 and failed the task.** First motion took 25.09 s and 25.61 s. The [controller guide](docs/dojo-carry.md) explains the two modes. The [step records](results/carry-motion.csv) and [timings](results/carry-runs.csv) are separate from the benchmark totals.

## Start here

The core package needs Python 3.10 or newer. Use a separate Python 3.11+ environment for the Qwen3.5 ranking worker. The following commands inspect the published trial data and preview a run without loading a simulator or model.

```bash
git clone https://github.com/modaxiansheng/AirDive.git
cd AirDive
python -m scripts.checkpoint_report
python -m scripts.crop_report
python -m scripts.number_report
python -m scripts.plus_panels
python -m scripts.base_report
python -m scripts.pro_report
python -m scripts.plus_report
python -m scripts.base_schedule
python -m scripts.report --check
python -m scripts.model_check --list
python -m scripts.eval --list
python -m scripts.eval base40 --dry-run
```

For a simulation, follow the [environment setup](docs/setup.md) first. Install the core package in the simulator environment and prepare the frozen model in a separate environment. Supply model weights and simulator assets locally.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python -m scripts.model_check ranker --weights "$QWEN35_DIR" --full
python -m scripts.eval base40 --device 0 --output runs/base40 \
  --weights "$QWEN35_DIR" --model-python "$PLANNER_PYTHON"
```

See the [evaluation guide](docs/evaluation.md) for the other batches. The [RoboTwin roster builder](docs/robotwin.md) reads the original task descriptions from your local checkout.

## What the controller does

- **Early approach.** [Source estimation](airdive_fast/source.py) and [short open-gripper movements](airdive_fast/evaluate.py) can run during language inference. The Base controller limits this preview to three control steps when the destination still needs confirmation.
- **Contact and transfer.** [Feedback control](airdive/control.py) tracks the measured hand pose. The [tabletop controller](scripts/twin_table.py) uses depth and visual grounding. The [kitchen feedback experiment](scripts/kitchen_feedback.py) checks changes in the scene between attempts.
- **Motion measurement.** A command can precede actual motion. AirDive tracks when the hand first moves 1 mm. On RoboTwin it checks the commanded arm after each [physics step](scripts/tick_twin.py). The measurement includes any wrist motion to clear the camera.

## What changes when a decision comes early?

On the A800, waiting for ranking succeeded in **186/200** matched Base trials. Overlapping ranking and control succeeded in **183/200**. First-motion P95 increased from **269.64 to 414.96 ms**. The number starting within 100 ms and eventually succeeding increased from 160 to 165. [Inspect the paired records](docs/base.md#matched-control).

### Six control conditions on GPU

[Inspect the 72 development trials](https://modaxiansheng.github.io/AirDive/#controls-study). With Joint, task progress came **71.69 ms earlier on Base** and **33.65 ms earlier on PRO** in the median warm pair against waiting. Five Base pairs and four PRO pairs had both events. Joint and waiting each solved four of six starts per suite. Fixed ranking and rules alone matched those success counts. [Read the protocol and limitations](docs/paired-controls.md).

[Does ranking change the outcome?](https://modaxiansheng.github.io/AirDive/#ranking-study) A second set of 72 development runs focused on 12 starts that previously used ranking. Compared with fixed order, Joint changed the first skill tried on six starts. The selected skill and native outcome stayed the same on all 12. [Aggregates and sampling](docs/paired-controls.md#does-model-ranking-change-the-outcome).

### Reusing the drawer preview

[Inspect 15 matched starts](https://modaxiansheng.github.io/AirDive/#frame-reuse). Reusing geometry before the first action raised the count of episodes that moved within 100 ms and eventually succeeded from **5 to 10**. All five gains came from one task. Both controllers solved 14/15 starts. [Code, timing and limitations](docs/joint-libero.md#when-the-preview-already-found-the-handle) · [30 rows](results/frame-reuse.csv)

[Combine reuse and immediate dispatch](docs/joint-libero.md#combining-reuse-and-immediate-dispatch). On a fresh run of the same 15 development starts, first-motion P95 fell from **167.30 to 74.75 ms**. Both controllers solved the same 14 starts. The combined mode used zero model rankings despite sending 15 requests. The 2,000-episode Base result is unchanged. [Inspect the paired rows](results/frame-combined.csv).

[Repeat on a second A800](docs/joint-libero.md#does-the-timing-result-repeat). With the same 15 development jobs on an A800 PCIe, first-motion P95 fell from **189.31 to 85.56 ms**. Both versions solved 14/15. The count that moved within 100 ms and eventually succeeded rose from 5 to 14. [30 rows](results/frame-repeat.csv) · [Paired chart](docs/frame-repeat.svg)

[Isolate the cost of waiting](https://modaxiansheng.github.io/AirDive/dispatch.html). We ran each of six previously observed Goal 5 starts four times. Both modes solved **10/12**. The count that moved within 100 ms and ultimately succeeded rose from **0/12 to 10/12** when the arm checked the ranker once and acted while the reply was pending. The chart shows every run, including the cold start.

[Check two more sets of 15 pairs](https://modaxiansheng.github.io/AirDive/#frame-extension). On different initial states, first-motion P95 went from **167.36 to 75.00 ms**. On different tasks it went from **72.18 to 71.70 ms**, with identical commands in every pair. Both policies solved all 15 starts in each set. These development inputs overlap Base. [Recompute the results](results/frame-extensions.md).

[Inspect the remaining four Goal tasks](results/frame-coverage.md). Each version solved **18/20**. Both failed on the same two Goal 8 starts. All 20 command sequences matched across versions. Together with the earlier panels, the timing comparison now covers five starts for each of the ten Goal tasks. These are 50 paired development inputs. The full Base evaluation uses a different protocol.

[Compare first motion with task progress](https://modaxiansheng.github.io/AirDive/paced-reuse.html) in a separate 15-pair A800 study. Both versions solved the same 14 starts. Reusing geometry increased timely successes from 4 to 9. Two push trials differed in how long they held position. [Per-episode records](results/paced-reuse.csv) · [Protocol](docs/joint-libero.md#two-drawers-and-a-push-control)

[**One overhead frame for two bowl handlers**](docs/joint-libero.md#one-overhead-frame-for-two-bowl-handlers) · On four selected PRO starts with a repeated render, median first motion fell from **409.52 to 253.15 ms**. All six development pairs, including two controls, matched on actions and feedback. This CPU experiment runs without a model. [12 records](results/bowl-pairs.csv) · [Reproduce](scripts/bowl_pairs.py)

### CPU pilot

![A CPU trial with the same initial state. Waiting consumed 158 of 220 steps. Early execution succeeded in 144 steps.](docs/timing.svg)

In this [24-pair CPU pilot](results/paired-timing.json), each pair shared a starting state, instruction and step budget. Eight outcomes changed from failure to success and one changed from success to failure. The early controller used a unique geometric match in every successful run. The model replied in parallel.

| Dispatch | Success | Median decision | Median policy time | First-motion P95 |
|---|---:|---:|---:|---:|
| Wait for ranking | 11/24 | 8.19 s | 11.07 s | 45.22 ms |
| Allow early execution | 18/24 | 0.94 s | 8.35 s | 76.13 ms |

Earlier decisions left more simulation steps for the task. First-motion P95 **increased** in this comparison. Motion includes camera clearance, so it can precede the decision in both runs. The pilot uses 8 Base and 16 PRO pairs, separate from the main GPU results. [Scrub through every pair](https://modaxiansheng.github.io/AirDive/#timing).

## Reproduce the experiments

The [Base GPU schedule](docs/base.md#rebuild-the-gpu-schedule) reproduces the ordered jobs from the 2,000-trial run. Its environment and source signatures are documented separately.

| Question | Code and protocol |
|---|---|
| When can the robot move before ranking finishes? | [Compare waiting and early execution](docs/evaluation.md#paired-libero-execution) on identical initial states. The log separates actions chosen by RGB-D rules from those chosen with model scores. |
| Does performance hold across seven perturbations? | [Run the 280-trial LIBERO-Plus grid](docs/evaluation.md#libero-plus-grid) with one local CPU ranker, one simulator and the perturbed agent camera. |
| How does the controller recover after a missed grasp? | [RoboDojo feedback](docs/robodojo.md#experimental-feedback-controllers) uses a fresh RGB-D view to look for a different contact. It can stage a block between arms when a supported area is visible. |

The experimental [RoboTwin wrist recovery](scripts/twin_clearance.py), [RoboCasa surface contact](scripts/kitchen_surface.py) and [RoboDojo transfer](scripts/dojo_transfer.py) controllers have separate schedules. The table below retains the original published batches.

## Earlier reference runs

The [Base task explorer](https://modaxiansheng.github.io/AirDive/#base-run) covers the initial 1,843/2,000 run. The [full PRO run](docs/pro.md) scored 6,082/8,000 (76.025%). Its [160 task and perturbation combinations](https://modaxiansheng.github.io/AirDive/#pro-run) are available for comparison with the complete joint run.

### LIBERO Base · 50 initial states per task

| Suite | Success | First motion P95 | No motion | Started within 100 ms and succeeded |
|---|---:|---:|---:|---:|
| Spatial | 496/500 | 69.73 ms | 0 | 494/500 |
| Object | 496/500 | 15.76 ms | 0 | 496/500 |
| Goal | 465/500 | 145.04 ms | 0 | 425/500 |
| Long | 386/500 | 461.74 ms | 17 | 209/500 |
| **All** | **1,843/2,000** | **408.07 ms** | **17** | **1,624/2,000** |

Qwen3.5-4B returned a ranking in every trial. Its ranking selected the skill in 70 cases. Language and geometry rules selected the skill in the remaining 1,930. The clock includes camera clearance. On Object, the first segment after clearing the view began at 1,158.09 ms P95. The first 1 mm alone says little about progress toward the task.

### LIBERO-Plus · 40 tasks under seven changes

The stratified CPU run succeeded in **197/280 trials (70.36%)**. Each original task contributed one instance of each change. Scores ranged from 21/40 for language changes to 35/40 for background changes. Of 83 failures, 48 had no matching skill, 9 stalled during motion and 26 ended with the goal unmet.

The first-motion P95 was 514.62 ms across the 252 trials with a measured displacement. In 71 of 280 trials, the hand moved within 100 ms and the task succeeded. This sample uses a quantized Qwen3-VL-4B text ranker on CPU. Its latency and success rate depend on a different setup from Base. The earlier 56-instance sample remains separate.

[Inspect all 280 outcomes](https://modaxiansheng.github.io/AirDive/#plus-grid) · [Sampling and metrics](docs/evaluation.md#libero-plus-grid) · [Trial data](results/plus-280.csv)

### Earlier fixed samples

The table contains complete batches. In the [RoboTwin extension](docs/robotwin.md#coverage-of-the-other-34-tasks), none of 61 completed episodes succeeded. Seven more layouts failed during initialization. The 22/32 result applies only to the original 16 tasks.

The earlier [episode ledger](results/episodes.csv) covers **492** controller trials, including failures and continuous-reward tasks. Each trial ID is the first 16 hexadecimal characters of SHA-256 over its sorted job JSON. The [roster checks](tests/test_ledger.py) match IDs to tasks, including both RoboTwin seeds when local descriptions are available. The ledger excludes camera frames, original benchmark text, machine locations and model weights. [Recompute the summaries](scripts/report.py) with the standard library.

| Evaluation | Outcome | Moved | P95 (ms) | Started within 100 ms and succeeded | Policy mean (s) |
|---|---:|---:|---:|---:|---:|
| LIBERO-Base | 72/80 (90.00%) | 80/80 | 41.93 | 72/80 | 8.01 |
| LIBERO-PRO | 87/160 (54.38%) | 150/160 | — | — | — |
| LIBERO-Plus | 49/56 (87.50%) | 54/56 | 328.10 | 18/56 | 18.68 |
| LIBERO-90 | 26/90 (28.89%) | 39/90 | 220.40 | 15/90 | 3.05 |
| RoboTwin 2.0 | 22/32 (68.75%) | 32/32 | 254.54 | 0/32 | 4.80 |
| RoboCasa365 Target50 | 0/50 (0.00%) | 35/50 | — | — | — |
| RoboCasa365 extra | 0/4 (0.00%) | 3/4 | 816.12 | 0/4 | 2.68 |
| RoboCasa365 feedback | 3/9 (33.33%) | 6/9 | 645.15 | 3/9 | 4.05 |
| robosuite | 6/6 (100.00%) | 6/6 | 69.11 | 6/6 | 4.21 |
| Gym ALOHA | 1/2 (50.00%) | 2/2 | 16.00 | 1/2 | 2.25 |
| dm_control | 0.28 mean reward | 3/3 | 1221.39 | — | 10.45 |

LIBERO-PRO used the A800 SXM for 98 trials and CPU for the final 62. RoboCasa365 Target50 used the A800 SXM for 46 trials and CPU for the final 4. The CPU runs used the same frozen weights with FP32 and Mesa rendering. Mixed rows leave P95, time-limited counts and mean duration blank. The [summary CSV](results/AirDive-results.csv) gives timing separately for each device.

RoboCasa365 Target50 uses a single plan with the mobile base stationary. Its three groups are reported separately in the CSV. Four additional atomic tasks and a three-task feedback experiment are separate evaluations. The feedback experiment uses three seeds and can revisit a Target50 instance with a different controller. All three feedback successes came from closing a drawer. Gym ALOHA and robosuite are small diagnostic runs. The dm_control value averages the three per-episode mean rewards. Each episode lasted 250 steps.

### Original 208 trials

These subsets of the table above appear once in the episode ledger. Results differ by camera access, hardware and model.

| Subset | Success | Moved | P95 (ms) | Started within 100 ms and succeeded | Policy mean (s) |
|---|---:|---:|---:|---:|---:|
| Base, initial state 0 | 38/40 (95.00%) | 40/40 | 40.62 | 38/40 | 8.26 |
| PRO, development subset | 62/80 (77.50%) | 73/80 | 191.60 | 54/80 | 6.83 |
| Plus, seven perturbations | 49/56 (87.50%) | 54/56 | 328.10 | 18/56 | 18.68 |
| RoboTwin, 16 tasks | 22/32 (68.75%) | 32/32 | 254.54 | 0/32 | 4.80 |

The ledger labels A800 SXM runs as `a800-bf16`, A800 PCIe runs as `a800-pcie-bf16`, full-precision CPU runs as `cpu-fp32` and quantized Plus runs as `cpu-gguf`.

## Interpretation

- **Training-free** means that evaluation uses frozen open-weight models, no demonstrations and no parameter updates. The handcrafted skills and language rules were iterated on development cases. The fixed results include previously inspected tasks. They do not establish zero-shot transfer to arbitrary unseen tasks.
- **Observations and models** vary by benchmark. Base, PRO and LIBERO-90 use Qwen3.5-4B for text ranking and allow additional overhead RGB-D. Plus uses a local quantized Qwen3-VL-4B text ranker with a single perturbed camera on CPU. The other reported suites use Qwen2.5-VL-3B-Instruct. GPU experiments used shared NVIDIA A800 hardware.
- **Latency** starts at policy entry after reset and initial observation. P95 uses linear interpolation over trials with measured displacement, including failures. Trials without motion stay in the success denominator. Mean policy time includes every verdict. The CSV also gives time with setup and mean policy time for successful trials. Shared-machine timings can vary with load.
- **Scope** is simulation. Base uses initial states 0 and 1. PRO and LIBERO-90 use one initial state each. Plus uses 56 perturbed cases. RoboTwin uses both seeds on 16 clean tasks without expert filtering. These samples cover only part of the available layouts. The [experimental RoboDojo runner](docs/robodojo.md) uses extra RGB-D observations. Its development trials are excluded from these tables.

## License

AirDive code is released under [Apache-2.0](LICENSE). Benchmark distributions, scenes, task descriptions, third-party libraries and model weights remain subject to their respective licenses. See [setup](docs/setup.md) for dependencies.
