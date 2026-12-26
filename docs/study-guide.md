> **Archived study guide.** Results and setup commands below describe the indicated releases. See the [current overview](../README.md), [current recount](../experiments/REPRODUCE.md) and [interactive recordings](https://modaxiansheng.github.io/AirDive/replays.html).

<div align="center">
  <img src="../docs/mark.svg" width="54" alt="">
  <h1>AirDive: When Do Corrective Schedules Transfer Across Robot Policies?</h1>
  <p>Archived study guide · Earlier experiments and releases</p>
  <p>
    <a href="https://modaxiansheng.github.io/AirDive/paper/AirDive.pdf">Earlier paper</a> ·
    <a href="https://modaxiansheng.github.io/AirDive/paper/AirDive-TR.pdf">Earlier technical report</a> ·
    <a href="https://modaxiansheng.github.io/AirDive/">Project page</a> ·
    <a href="https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf">December 21 draft</a> ·
    <a href="#run-on-cpu">Reproduce the tables</a> ·
    <a href="../docs/transfer.md">New server</a> ·
    <a href="../docs/models.md">Models</a> ·
    <a href="https://modelscope.ai/models/songziying/AirDive">ModelScope weights</a> ·
    <a href="../controllers/README.md">Code for the final scores</a> ·
    <a href="../results/README.md">Evaluation logs</a> ·
    <a href="../docs/benchmark-history.md">Earlier benchmarks</a>
  </p>
</div>

## When do corrective schedules transfer?

A robot can take a corrective step before it acts, such as looking again. The step is worth the mistakes it corrects, and those mistakes belong to the policy. A schedule that is best for one policy can therefore be wrong for another.

| Held-out starts of 27 LIBERO-PRO tasks, simulation | Successes per 100 requests (95% interval) |
|---|---:|
| Loss when π0.5 and OpenVLA-OFT exchange schedules | **13.9** (6.8 to 21.4) |
| Value of the own schedule over an even spread, three policies | 11.9 (6.9 to 17.4) |

For the two learned policies the step looks from overhead and moves the gripper above the target. Most of its gain needs no new image: of 240 starts, 120 for each, they solve 129 with the overhead image, 124 with the first image and 91 without the step. Tasks whose command names another object supply 12.8 of the 13.9 points.

- [experiments/learned_policies](../experiments/learned_policies/README.md) has the outcome of all 7,440 episodes, the code of the step, and a script that recomputes these numbers.
- [experiments/camera_schedules](../experiments/camera_schedules/README.md) decides exactly when policies can share a schedule, how much a shared schedule can lose, and how far a rival's score moves over tied schedules.

## Results on seven benchmarks

| Benchmark | Successes / starts | AirDive (%) | Reference (%) | Higher result (%) |
|---|---:|---:|---|---|
| LIBERO | 1,905/2,000 | **95.25** | 89.75 EVA | 98.50 RAX |
| LIBERO-PRO | 6,483/8,000 | **81.04** | 80.6 PyRUA-Coder (800 starts) | 93.89 K9D-v2 (same start indices) |
| LIBERO-90 | 4,197/4,500 | **93.27** | 54.4 RACaP (90 starts) | 98.12 RLinf-VLA (reinforcement learning) |
| LIBERO-Plus | 9,446/10,030 | **94.18** | 90.5 RALLY | 95.1 Motubrain 2.0 (trained) |
| RoboTwin 2.0 | 188/250 | **75.20** | 68.8 PyRUA-Lean | 80.5 RALLY (14 tasks) |
| RoboCasa365 atomic | 62/90 | **68.89** | 65.6 PyRUA-Lean | 92.2 Auriga |
| RoboCasa365 composite | 20/160 | **12.50** | 20.0 PyRUA-Lean | 62.5 Auriga |
| RoboDojo | 3,844/6,300 | **62.29** | 52.91 PyRUA-Lean RGB-D | 82.82 PyRUA-RSI (RGB, seed 0) |

Refusals and missing verdicts count as failures. Development used scored tasks or starts on every benchmark. The RoboDojo programs derive from PyRUA-RSI, 34 of 54 unchanged. [Conditions, sources and counts](../results/final/README.md)

**Code.** [controllers](../controllers/README.md) holds the controllers for LIBERO-Plus, RoboTwin 2.0, RoboCasa365 and RoboDojo, with the outcome of every start and a script that recomputes each score.

## When does another view help?

**How often does a robot need another picture to fix a grasp?** Asked to pick up soup, AirDive initially labels both cans as soup. Comparing their lids in the same image moves the grasp 108.2 mm from the sauce to the soup. Across 48 matched starts, this change cuts the advantage of an overhead view from 32 successes to four.

[**Watch 22 robot replays**](https://modaxiansheng.github.io/AirDive/replays.html#films) · [Compare four matched starts](https://modaxiansheng.github.io/AirDive/replays.html#pairs) · [Replay index](../docs/videos/records.csv)

<a href="https://modaxiansheng.github.io/AirDive/replays.html#films"><img src="../docs/videos/between.jpg" width="32%" alt="Select a bowl between two dishes"> <img src="../docs/videos/stove.jpg" width="32%" alt="Turn on the stove and place a moka pot"> <img src="../docs/videos/fill.jpg" width="32%" alt="Open the drawer and place the bowl"></a>

The videos replay 4,350 archived actions from selected development runs at 20 Hz. We matched every measured hand position, finger reading and terminal flag. These examples use separate controllers and contribute no benchmark scores.

[![The original grasp solves 12 of 48 starts, reassignment in the same image solves 40, and an overhead view solves 44. Each column compares all three choices on one start.](../docs/figures/panorama.png)](https://modaxiansheng.github.io/AirDive/replays.html#taskChanges)

Each of the four basket tasks still has one start that benefits from looking. A policy using only the task name must request all 48 views to find those four. In retrospective replay, disagreement between two ways of naming the lids identifies the four starts. Varying the green threshold within its calibration range preserves 44 successes and costs four to twelve views.

[![AirDive compares lid colors, executes the revised grasp and tracks the finger gap through a test lift.](../docs/figures/pipeline.png)](../docs/figures/pipeline.png)

[Follow the grasp in the technical report](https://modaxiansheng.github.io/AirDive/paper/AirDive-TR.pdf#page=3) · [Compare the can positions](https://modaxiansheng.github.io/AirDive/replays.html#canExchange)

**Which drawer transfers need another view?** AirDive fits a bowl rim against the height of the surface named in the instruction. If a second fit still leaves only one candidate, it requests an overhead view. We reconstruct the selective policy and direct switching from executed branches on one drawer task across 53 layouts with controlled depth changes. Both solve 105/105 inputs. AirDive uses 20 overhead images and keeps 92 placements stable through withdrawal. Direct switching uses 105 images and keeps 91 stable.

At a budget of 20 views, uniform allocation gives 88.81 expected successes. The best policy using the primary image alone reaches 95. The second fit separates inputs that look identical initially, allowing AirDive to attain the full-information bound of 105.

**What if we spend five more views?** Among the other 85 inputs, switching to an overhead grasp improves stability on five, harms it on six and leaves 74 unchanged. Choosing five uniformly gives 91.94 stable placements on average. Only one of the 32,801,517 choices reaches 97 in hindsight. In a separate retrospective split, a rule learned on the first 32 inputs picks the four necessary views on the remaining 73. All 73 succeed and 65 remain stable.

With equal access to depth and two views each, AirDive and V460 solve 11 and 10 of 16 held-out layout pairs. Only one verdict changes. The script `information/visibility.py` inside the report archive enumerates every rectangular rule matching the 24 development triggers.

**When does order matter?** On these held-out pairs, a monotone visibility rule that serves every match needs at least three views to cover layout 10 Band alone. Stopping at the first match in the recorded order costs one. Both rules need at least six views to cover both critical inputs. [Check the arrival order](https://modaxiansheng.github.io/AirDive/paper/AirDive-TR.pdf#page=117).

Across 88 triggered drawer inputs in the first three controlled tests (Full/Local, Matched and Rim), AirDive uses 19 overhead views versus 88 for direct switching. Both policies solve 88/88 inputs and each keeps 76 placements stable through withdrawal. **AirDive cuts cumulative CPU time from image availability to the first simulator response by 16.6% (37.30 s versus 44.74 s).** It is faster on 31/44 layouts, saving a median 146 ms per two-input layout.

On Full/Local alone, AirDive uses 16 overhead views versus 32 and takes 0.55 s longer in total because half the inputs still need an overhead view after refitting. [Read the derivation](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.W).

**Where should 14 views go?** On 28 basket starts with unmodified depth, an overhead view helps on 13. Reserving two views per task caps success at 22/28. Pooling the same budget across tasks lets two rules reach 28/28 in replay. [Compare the allocations](https://modaxiansheng.github.io/AirDive/paper/AirDive-TR.pdf#page=106).

**When does a second grasp help?** On 40 starts where two finger-opening alarms disagree, continuing the motion and confirming the lift visually each solve 29. The policy that retries when time and clearance permit solves nine. Of 34 starts with a distinct recorded retry, none succeeds only on retry. [Inspect the paired outcomes](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#page=116).

**AirDive Joint reaches 95.25% on LIBERO Base and 81.04% on LIBERO-PRO.** Across the full PRO evaluation, Joint gains 404 starts and loses 3 against Original. Seven of 40 tasks improve. Goal contributes 229 net successes, Long 122 and Object 50. All 2,500 Spatial verdicts across Base and PRO stay the same. Plus compares against Q4 on a development set. RoboDojo reports completion bounds for separate programs.

On the upper-drawer task Joint solves 176/200 versus K9D-v2’s 165/200. Over all of PRO, K9D-v2 leads 7,511 to 6,483. On the two largest EmboDive lists Joint solves 73/80 and 127/160 against 58/80 and 108/160. Protocols differ across systems.

To redraw Figures 1 and 2 of the December 21 draft from the recorded can positions, outcomes and hand motion, install NumPy and Matplotlib and run `python3 scripts/first_figure.py figure1.png --pipeline figure2.png`. The script reads the bundled report archive. Liberation Sans reproduces its typography.

For the camera and retry analyses, extract the [report source](../docs/paper/AirDive-TR-sources.zip) and run these checks from the extracted folder. They use recorded branches and the Python standard library.

```sh
python3 -IBS information/cellcost.py
python3 -IBS information/budget.py
python3 -IBS information/transferfit.py
python3 -IBS information/liftflow.py
```

## Reproduce AirDive on another server

**[换机快速复现指南](https://modaxiansheng.github.io/AirDive/quickstart.html) · [中文 Markdown](../docs/quickstart.zh-CN.md) · [Launcher source](../portable/)**

From an empty Linux directory with Python 3.10+, curl, Bash and GNU coreutils, run this to verify 707 files and recalculate the released scores. The first run fetches about 201 MB unless you already have `AirDive-policy.zip`. No GPU or account is required.

```bash
curl -fL --retry 3 https://modaxiansheng.github.io/AirDive/AirDive-start.zip -o AirDive-start.zip &&
echo 'f894aeefba60d8a8a618e60544e188981abe93d13b6eb48d67b58faa36a9909c  AirDive-start.zip' | sha256sum -c - &&
python3 -IB AirDive-start.zip offline
```

The launcher tries GitHub first. Append `--mirror-first` to prefer ModelScope for code and simulator inputs. Expect **95.25% Base**, **81.04% PRO** and `Offline checks passed`. To run fresh simulations after [installing uv and Mesa](../docs/transfer.md#prepare-a-clean-linux-host), use `python3 -IB AirDive-start.zip physics` or `python3 -IB AirDive-start.zip cpu`. The CPU check runs three diagnostic episodes and fetches only the 4B ranker. For the full benchmark, see the [GPU protocol](../docs/transfer.md#launch-the-original-gpu-protocol).

### From a Git checkout

Run the first command offline from a clean checkout with Python 3.10+ and GNU coreutils. The next two commands provision the [Linux simulator](../docs/transfer.md) and run new diagnostics with real RGB-D observations. The CPU run downloads the frozen Qwen3.5-4B checkpoint and executes three complete episodes. Read the system requirements and upstream terms before downloading.

```bash
bash reproduce.sh
bash env/rebuild.sh physics
bash env/rebuild.sh cpu
```

**ModelScope.** Use `python3 -IBS get_weights.py ranker --download` before the CPU run to populate its checkpoint cache from [the public mirror](https://modelscope.ai/models/songziying/AirDive). Choose `all` to fetch all model profiles, licenses and the optional Plus projection file. See [the frozen release](../docs/models.md#modelscope-downloads) for the file list and integrity checks.

[Rebuild 28 GPU shards](../docs/joint-rerun.md) · [Simulator checks](../docs/simulator-transfer.md) · [Model revisions and digests](../docs/models.md) · [Recompute scores](../docs/reproduce-scores.md) · [2,293 development records](../results/development-logs/) · [RoboDojo coverage](../results/robodojo-snapshot/)

For the new experiments, see the [observation policies](../experiments/observation/), [perception cache design](../experiments/perception_cache/) and [RGB controls](../experiments/rgb_controls/). The public records exclude private machine logs, raw prompts and restricted assets.

## Which benchmarks have we tested?

**The table below lists earlier runs.** The [final results](../results/final/README.md) replace its LIBERO-90, LIBERO-Plus, RoboTwin and RoboCasa365 Target50 rows.

**Seven evaluations and three small pilots.** [December 21 draft, Table 16](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#page=83) · [Report, full inventory](https://modaxiansheng.github.io/AirDive/paper/AirDive-TR.pdf#page=9) · [Failure analysis](https://modaxiansheng.github.io/AirDive/paper/AirDive-TR.pdf#page=10)

Base, PRO, LIBERO-90 and Plus are four separate LIBERO evaluations. RoboTwin, RoboCasa365 and RoboDojo make seven. The remaining three are small pilots. Repeated runs and changes of controller do not increase this count. Joint runs on Base, PRO and a Plus development panel. [Filter by coverage on the project page](https://modaxiansheng.github.io/AirDive/replays.html#allBenchmarks).

| Benchmark | Protocol | Result |
|---|---|---:|
| LIBERO Base | Full · Joint · 40 tasks | 1,905/2,000 · 95.25% |
| LIBERO Base | Full · Replay · same starts | 1,906/2,000 · 95.30% |
| LIBERO-PRO | Full · Joint · four changes | 6,483/8,000 · 81.04% |
| LIBERO-90 | Full · Earlier system · 262 interruptions counted as unsuccessful | 1,341/4,500 · 29.80% |
| LIBERO-Plus | Subset · Joint · development panel | 164/280 · 58.57% |
| LIBERO-Plus | Subset · Q4 · same panel | 227/280 · 81.07% |
| LIBERO-Plus | Subset · Q4 · second panel, 240 shared source states | 223/280 · 79.64% |
| RoboTwin 2.0 | Subset · Clean · one seed, one setup error | 11/49 · 22.45% |
| RoboTwin 2.0 | Subset · Clean · two earlier seeds, seven setup errors | 22/93 · 23.66% |
| RoboTwin 2.0 | Subset · Randomized · 329 candidates, 225 valid | 39/225 · 17.33% |
| RoboCasa365 | Subset · Target50 · 50 tasks, five seeds | 0/250 · 0.00% |
| RoboDojo | Subset · Development P · raw count, five-capability mean 63.33% | 35/54 · 64.81% |
| RoboDojo | [Stopped · 6,300 planned](../results/robodojo-snapshot/) | 6,182 verified · 118 unresolved |
| RoboCasa365 | Pilot · Feedback pilot | 3/9 |
| RoboCasa365 | Pilot · Extra pilot | 0/4 |
| robosuite | Pilot · Lift and Stack | 6/6 |
| Gym ALOHA | Pilot · Two episodes | 1/2 |
| dm_control | Pilot · Three episodes · mean reward | 0.28 reward |

The [clean trials](../docs/robotwin.md) used custom instructions and no expert screening. The randomized protocol excluded 50 expert rejections and 54 technical exceptions. The two kitchen pilots do not alter Target50. RoboDojo development and supplemental attempts are separate from the original run. The [five-capability score](../results/final/README.md) counts the 118 unresolved starts as failures. [Earlier checkpoint](../docs/checkpoint.md) · [Base and Replay](../results/base-replay.csv) · [Plus completion](../results/plus-completion.csv) · [Historical pilots](../results/episodes.csv).

**Where do 23 additional successes come from?** We ran two rule-based controllers on [one previously seen start per LIBERO-90 task](../docs/libero90-pairs.csv). Both see the same image and initial state. Adding drawer, book and tray routines to four skills raises success from **28/90 to 51/90** without any losses. Neither version uses an online ranker. The initial 29 pairs account for all 23 gains. Commands agree on the remaining 61 pairs. This development comparison uses a different controller from the 4,500-start benchmark.

| Routine | Four skills | Expanded | Extra images, before / after |
| --- | ---: | ---: | ---: |
| Drawers | 0/6 | 6/6 | 0 / 0 |
| Books | 1/10 | 9/10 | 0 / 0 |
| Trays | 0/10 | 9/10 | 0 / 12 |
| Original path | 27/64 | 27/64 | 20 / 20 |

On 60 starts where neither version takes an extra view, success rises from 11 to 25. On trays, the new routine and camera use change together. Seven expanded runs meet the native goal during placement with the gripper still closed. The CSV marks these endpoints, the initial 29 pairs, and counts of extra images. The remaining pairs were added to cover all 90 tasks.

**Which can is soup?** The detector calls both cans soup. With one of each product in the scene, AirDive can compare the lids and assign the names together. Swapping the cans changes which side holds the soup. The larger region stays on the left.

[![Reassignment moves the first grasp by 108.2 mm and preserves the second after the cans exchange positions](../docs/figures/cans.png)](../docs/figures/cans.png)

Across 48 inputs from 12 resets, the original projection (N) solved **12/48**, same-image reassignment (K) **40/48** and an overhead view on every input (D) **44/48**. K recovered 29 of 32 gains from D and lost one original success. A green-channel threshold solved **42/48**. We chose this control after inspecting the results, calibrated it on eight development images, reused 45 trajectories where its decisions matched K and executed the three changed decisions. Ordering by green intensity, also chosen post hoc, matched all **44/48** overhead successes with zero new views. It shared 44 decisions with K and two more with the threshold. We ran the two remaining grasps.

With 24 extra views pooled across these inputs, choosing between N and D in hindsight yields at most **36/48**. The difference of four successes for K has a 95% bootstrap interval of −3 to 10, resampling resets within each of the two scenes. [Paired outcomes](https://modaxiansheng.github.io/AirDive/paper/AirDive-TR.pdf#page=107) · [Color controls and tray transfer](https://modaxiansheng.github.io/AirDive/paper/AirDive-TR.pdf#page=108)

On a separate LIBERO-90 coverage check, the integrated controller solved 52/90 first starts. It lacked an applicable skill on 29 and failed after motion on nine. The historical controller solved 28/90 at the same indices. All 90 settled states differed between controllers. These starts are separate from the matched 90-start comparison above.

In a separate LIBERO-90 development run with online instruction scoring, the controller solved **266/450** starts. On 20 paired inputs, correcting front-to-back ordering recovered 15 failures. An inner-rim grasp recovered two more on the ten stacking starts. Both interventions reused language scores and re-executed the motions. The 450-start result retains the original outcomes.

With the corrected order and the original grasp rule fixed, AirDive solved 2,564 of 4,050 additional LIBERO-90 starts. On the 270 ordered-bowl starts, an overhead view completed 12 of 17 partial detections. All 12 transfers succeeded. On 43 other starts, all three bowls were visible at the outset but the arm stalled in transport.

**What does a new view add to a different grasp?** [PyRUA-Skydive](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/80838c818d8cadf0ca5f4cd409378ab053e77a33/README.md) streams several cameras at 15 Hz and maps clicks to 3D points. AirDive asks how often a new view beats a different grasp computed from the same image. Across 48 inputs with two cans, an overhead view corrected 32 failures of the original grasp. Reassigning both names on the first image reproduced 29 corrections and lost one original success. Four inputs still benefited from looking.

The independent [Skydive Robot Harness](https://github.com/by-luckk/skydive-robot-harness/blob/078a2cd803f46bbc3ee52c72218f92b513564f4e/RESULTS.md) reports ten fixed RoboDojo tasks. Coin deposit lacks an original AirDive verdict. On the nine shared indices, AirDive solved seven, Skydive solved two on first attempts and seven on latest complete retests. AirDive alone hung mugs. Skydive alone stacked bowls. Images, tools and attempt histories differed. Run `python3 -IBS information/skydive.py` and `python3 -IBS information/ordered.py` in the extracted [technical report archive](../docs/paper/AirDive-TR-sources.zip) to check the counts.

**Which tray transfers need another observation?** We held the skill fixed and varied when it could ask for overhead RGB-D. Ten tasks contributed one familiar start and two newly sampled layouts each. Within a triplet the policies share the initial state, instruction, calibration, image and clearing commands.

| Policy | Familiar starts, success / extra images | New layouts, success / extra images | New layouts, uninterrupted goal over 50 withdrawal steps |
| --- | --- | --- | --- |
| Project the first image | 7 of 10 / 0 | 12 of 20 / 0 | 11 of 20 |
| Acquire every requested view | 9 of 10 / 12 | 20 of 20 / 24 | 16 of 20 |
| Selective acquisition | 10 of 10 / 3 | 17 of 20 / 6 | 14 of 20 |

On the 20 new layouts, two selective requests locate tomato sauce. Four follow a stacking attempt, enabling three transfers. In two misses the program merged two regions carrying the same predicted name. The fingers contacted tomato sauce instead of the requested soup. In the third miss, the refreshed image yielded no bowl rim after stacking. Each policy has as many stable placements over the final 20 withdrawal steps as native successes. The uninterrupted goal check is separate.

Copying the initial and post-stack requests from one familiar start per task predicts all 20 new request patterns. Task 59 requests an initial view and tasks 63 and 64 request one after stacking. This simple schedule matches the decisions on these layouts.

**When does the schedule change?** On 36 further starts, the frozen schedule and the visual policy agree at 39 of 40 decisions. One missing ketchup proposal separates them. They solve 34 and 35 with 10 and 11 extra images. On 24 starts with both options executed, a pooled budget of seven views covers all native gains. Exactly one per pair permits at most 21 successes with twelve views. Three pairs need both images.

**What helps after the grasp?** On 16 other can transfers, changing only placement and release height preserves 16 native successes with each policy and improves uninterrupted withdrawal from 13 to 16. A separate analysis aligned to final robot contact gives 14 versus 16 stable placements. All eight additional controls pass under both settings. From the extracted report archive, run python3 -IBS information/allocate.py and python3 -IBS information/landing.py to reproduce the two analyses.

The report archive includes information/tray.csv and information/check.py. They reproduce the paired counts and enumerate 59,049 choices of one policy per task. With a six-image cap the best such choice in hindsight solves 18 layouts. The frozen selective policy solves 17. See [Appendix Y of the December 21 draft](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.Y) and Technical Report Appendix M.

**What can the gaps change?** The original run has 3,844 wins among 6,182 verified slots. Counting the gaps as failures and giving each capability equal weight, the mean is **62.29%**. The measured first-motion P95 is 17.776 s on 6,143 observations. At most 5,839 starts could have moved before five seconds, even counting the 39 missing times and all 118 unresolved slots as early. With 6,300 times the original audit interpolates between ranks 5,985 and 5,986. The necessary count below five seconds is at least 5,985, the same lower bound obtained by nearest rank. Even the optimistic count falls short by 146. Run `python3 -IBS incomplete/check.py` in the [report archive](../docs/paper/AirDive-TR-sources.zip).

**Where do the 65 lost successes go?** On the same 280 Plus starts, Joint gains two and loses 65 relative to Q4. In those 65 losses, 22 have no task command, 16 have a command without a recorded progress time and 27 show progress before failure. In RoboTwin's earlier two-seed evaluation the first 16 tasks yield 22/32. The other 34 yield 0/61, with seven setup errors. The controller shifts from specialized routines on all 32 initial starts to generic control on 53 of 61 later starts. On Target50, all 180 trials with measured motion fail and the other 70 take no step.

In the [report archive](../docs/paper/AirDive-TR-sources.zip), run `python3 -IBS roster/check.py` to check these counts and `python3 -IBS dojogroups/check.py` for all 54 configurations and three seeds of the frozen RoboDojo run.

## Which long tasks separate the systems?

On LIBERO Base Long, AirDive solved **85/100** starts. Two tasks account for 20 of the 41 extra successes over GPT-6 Astra. AirDive solved all ten starts on the book task and all ten on the mug and pudding task. Astra solved neither. Astra led by one each on the cheese and butter task and the two-pot task (1 and 8). The systems tied on tasks 2 and 7.

[See the tasks by name](https://modaxiansheng.github.io/AirDive/replays.html#longModels). Each column gives successes out of ten for the original task ID. [Tables 3–8 of the LIBERO-10 study](https://arxiv.org/html/2610.30051v1#S3) report the six models at high reasoning effort. Both studies use initial-state indices 0–9. Those models use two RGB views and robot state to issue pose commands within 900 steps. AirDive uses RGB-D skills and a 520-step limit.

| System | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AirDive Joint | 10 | 9 | 8 | 10 | 6 | 10 | 10 | 9 | 5 | 8 | 85/100 |
| GPT-6 Astra | 9 | 10 | 8 | 2 | 0 | 0 | 0 | 9 | 6 | 0 | 44/100 |
| Gemini-4 Argon | 10 | 10 | 6 | 2 | 0 | 2 | 0 | 10 | 2 | 1 | 43/100 |
| GPT-6.1 Sol | 9 | 9 | 4 | 0 | 0 | 2 | 0 | 5 | 4 | 0 | 33/100 |
| Claude Opus 5.5 | 8 | 9 | 8 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 33/100 |
| Claude Opus 5 | 1 | 2 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 6/100 |
| GPT-6 Luna | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/100 |

**Two mug tasks.** Across all 18 model and effort settings, tasks 4 and 6 each had **0/180** successes. Each setting repeated the same ten starts. AirDive solved **16/20** across those two tasks. [Dispatch records](../results/base-paired.csv) show the controller used the skill ranking on only one of 100 starts and that trial failed. This comparison cannot isolate the effect of the language model.

**What if the model stays fixed?** In a separate experiment, [PyRUA-Lean, Table 14](https://arxiv.org/html/2610.01939v2#A7) kept GPT-6 Astra and the frozen π<sub>0.5</sub> policy fixed on 200 LIBERO-PRO instances. Tools with images after each move solved **166/200**. With images on request, tools solved **137/200** and code solved **188/200**. Switching to images on request alone cost 29 successes. The authors used a different PRO sample from AirDive.

The [technical report archive](../docs/paper/AirDive-TR-sources.zip) includes `models/long.csv` for every task and reasoning level and `models/images.csv` for the PyRUA-Lean comparison.

## When does another look change a command?

On **16 development layouts**, selective and mandatory review issued the same commands and solved the same **11/16**. Selective review made **36 visual queries instead of 62**. It skipped 14 rereads during target selection and 12 after lifting. Both policies kept all five extra overhead views. A policy with no extra review solved 10/16. [Compare the four groups](https://modaxiansheng.github.io/AirDive/replays.html#queryResults).

Across eight other layouts, reversing the spatial instruction changed the first movement in all 48 paired comparisons. At fixed polarity, changing the skill order left the commands unchanged. The reversed goal was constructed. Each scene offered only one eligible skill. In a separate 12-layout study, a check detected an empty grasp with 112 steps left. The retry required 120. All four policies solved 11/12 and none retried.

The three studies cover 192 executions on 36 generated layouts. The first cabinet batch had a setup error. We excluded all 60 affected executions and registered 16 replacement layouts with verified support conditions. No development execution changes a benchmark result. The [evidence archive](../docs/paper/AirDive-evidence.zip) contains the derived tables and offline checks in report/review, report/relation and report/coverage.

### Earlier progress and an earlier finish

The hand moved 1 mm toward its waypoint earlier in **15/15 moving pairs**, with a paired median lead of **29.56 ms**. Neither controller issued a command on the remaining layout. Only 9/16 episodes ended sooner. Skipping all same-frame rereads reproduces the selective schedule. An offline rule using only the stage and evidence category reproduces all 31 proceed or stop decisions with 33 calls. We have no success rate for that unexecuted rule.

[![Paired first progress, full episode time and the eight replay costs preserving all decisions](../docs/figures/cost.png)](https://modaxiansheng.github.io/AirDive/replays.html#queryResults)

### Would a second view change which bowl the robot grasps?

[Compare six policies on the same 27 layouts](https://modaxiansheng.github.io/AirDive/replays.html#targetChoice). Each LIBERO-PRO Spatial scene contains two black bowls. On **26 extra views**, the overhead camera uniquely matched an existing candidate **20 times** and changed the choice **0 times**. Height, Support, Gated and Wait issued identical commands on every layout.

| Policy | Correct choice | Correct lift | Native | Stable | Image reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original · dispatch and previews | 24 | 21 | 21 | 20 | 45 |
| Frame · original selector, one view | 21 | 18 | 18 | 16 | 27 |
| Height · add rim proposals and rank by height | 26 | 23 | 23 | 21 | 27 |
| Support · require a unique match to override Frame | 26 | 23 | 23 | 21 | 27 |
| Gated · allow Support an overhead check | 26 | 23 | 23 | 21 | 53 |
| Wait · pause Support for the same extra time | 26 | 23 | 23 | 21 | 27 |

Height recovered two drawer placements over Original and lost none (exact two-sided sign test, p = 0.50). Against Frame it gained five with no losses (p = 0.0625). That comparison changes both proposals and ranking. The five gains came from just two of nine task and perturbation groups (grouped sign test, p = 0.50). Applying the height rule to the old list offline reproduces all 27 original single-frame choices. The expanded list adds five targets and three distractors. Every initially wrong choice after expansion lacks a selectable target, leaving no opportunity for a fixed-list camera to improve identity. Only Original retained the full dispatcher. The overhead check took a median **336.76 ms** when triggered in offline CPU simulation.

On the remaining drawer miss, only the distractor survived detection. The gate needed two candidates, so every policy lifted the wrong bowl. In three Swap layouts every policy chose correctly but stopped before closure. A separate 32-step withdrawal check required continuous success, separation and limited drift. One cabinet placement lost success briefly even though its final frame passed.

These 162 development trials contribute no benchmark scores. Each pair shares a layout, instruction and initial image. Extract the [report source](../docs/paper/AirDive-TR-sources.zip) and run `python3 -IBS targetchoice/check.py` and `python3 -IBS ranks/check.py` there to verify paired tests and candidate rankings.

### Can the robot find the missing bowl in the first image?

[Compare five policies on 41 new layouts](https://modaxiansheng.github.io/AirDive/replays.html#refitChoice). The earlier 27-layout study allowed the overhead camera to choose only among existing candidates. Here we also let it add a missing candidate and tested the same rim fitter on the original image. The bowl studies number tasks from one. The cross-system tables start at zero, so drawer S5 maps to S4. Each entry gives **native successes / stable withdrawals**. The three groups use separate layouts.

| Development group | Layouts | Height | Matched wait | Overhead rerank | Overhead add | Same-frame refit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Natural | 24 | 21 / 21 | 21 / 21 | 21 / 21 | 23 / 23 | 23 / 23 |
| Nearly level bowls | 8 | 8 / 7 | 8 / 7 | 8 / 7 | 8 / 7 | 8 / 7 |
| Artificial depth removal | 9 | 3 / 2 | 3 / 2 | 3 / 2 | 9 / 8 | 3 / 2 |

Both natural selection errors involved a missing drawer bowl on Object S5. Refit and overhead addition corrected both from the first command (each gained two successes and lost none against Height, paired two-sided exact p = 0.50). Both still missed one grasp after choosing correctly. The 95th percentile time from image availability to the first step returning was **343 ms** for refitting and **909 ms** for overhead addition in local CPU simulation. Refitting used no extra images.

The near-level test produced no wrong choices. Only after we deliberately removed depth 40–240 mm above the table from the first view did overhead addition beat refitting. It recovered six targets while the overhead depth stayed intact. This stress test cannot estimate natural failure rates. None of the 205 runs contributes to benchmark scores. The [report archive](../docs/paper/AirDive-TR-sources.zip) includes `refit/trials.csv`.

**How many extra views are needed in replay?** To match the overhead policy on every natural layout, the recorded branches need two views for the exact commands and zero for the success verdicts. The masked layouts require six for either goal. A post hoc rule based only on initial height error selects exactly the same branches as one that checks whether refitting adds a point. We compared the two rules only in replay on those 41 layouts. Use `python3 -IBS refit/floor.py` in the archive to verify.

### Does refitting first change when the robot looks overhead?

[Compare six policies on 36 new layouts](https://modaxiansheng.github.io/AirDive/replays.html#stopChoice). We fixed both rules before screening and executed each policy twice per layout, once with the original image and once with depth removed 40–240 mm above the table. The feedback rule (A) refit the original image **23 times**. The initial error rule (B) refit it **once**. Both requested the same 22 overhead views and produced identical complete command sequences on all 72 inputs, including seven with no commands.

Each cell shows **native successes / continuous successes**. Continuous success must hold through 32 additional withdrawal steps. The stricter check for hand separation and object drift gave the same counts here.

| Layouts | Main image | Height | Matched wait | Always refit | Always add | A · Feedback | B · Initial error |
|---|---|---:|---:|---:|---:|---:|---:|
| Natural · 22 | Original | 20 / 20 | 20 / 20 | 21 / 20 | 21 / 20 | 21 / 20 | 21 / 20 |
| Natural · 22 | Depth removed | 3 / 2 | 3 / 2 | 3 / 2 | 22 / 18 | 21 / 17 | 21 / 17 |
| Nearly level · 6 | Original | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 6 |
| Nearly level · 6 | Depth removed | 0 / 0 | 0 / 0 | 0 / 0 | 3 / 3 | 0 / 0 | 0 / 0 |
| Transfer · 8 | Original | 8 / 7 | 8 / 7 | 8 / 7 | 8 / 7 | 8 / 7 | 8 / 7 |
| Transfer · 8 | Depth removed | 4 / 3 | 4 / 3 | 4 / 3 | 8 / 7 | 8 / 7 | 8 / 7 |

On 22 masked inputs A refit before looking overhead while B went straight overhead. Both stopped on all seven masked inputs with no feasible candidate. Always adding an overhead view recovered **4/7**, all stable. Only one drawer layout had one feasible candidate under both inputs, and its error crossed B’s 67.5 mm cutoff. These data cannot isolate a benefit from refit feedback or establish that the rules are equivalent. The 432 development runs add no benchmark scores. The [report archive](../docs/paper/AirDive-TR-sources.zip) includes `stopping/trials.csv`.

**Why did the other three stop?** The extra view supplied both bowls on each masked cookie-box layout. The target was within 0.85 mm of the expected rim height but lacked the support cue. The other bowl had the cue, with height error above 12 mm. Increasing the tolerance to 13 mm in a replay would select that distractor in all three. Using support only to break close ties and using height alone both selected the correct proposal on all 36 overhead images. These are offline checks before insertion. Extract the [report source](../docs/paper/AirDive-TR-sources.zip) and run `python3 -IBS stopping/binding.py` to reproduce them.

### When the initial detection is identical, does refitting help?

[Inspect the paired outcomes](https://modaxiansheng.github.io/AirDive/replays.html#pairedView). On **16 new drawer layouts**, the initial image had a fixed depth mask and yielded one candidate. For the second search we either restored the same frame’s original depth (full) or left the mask in place (local). Initial candidate lists and unrounded height errors matched exactly within each pair. Counts show native success / stable withdrawal.

| Policy | Full | Local | Stable in both | Overhead views | Sum of first-step return times |
|---|---:|---:|---:|---:|---:|
| A · Refit feedback | 16 / 13 | 16 / 14 | 13/16 | 16 | 17.28 s |
| B · Initial error | 16 / 14 | 14 / 12 | 12/16 | 28 | 16.19 s |
| Add · Always look overhead | 16 / 14 | 16 / 14 | 14/16 | 32 | 16.73 s |

Only layouts 6 and 10 met the prespecified criterion of a single candidate with error above 15 and at most 67.5 mm. Both were on Object S5, within 0.125 mm of the upper bound. With full depth both policies succeeded. With the mask in place B lifted the distractor, while A requested an overhead view and recovered both placements (paired interaction, exact p = 0.50). Across all 16 local inputs the native gain over B was **2/16**, with a conservative 95% interval from −23.4 to +47.1 percentage points.

A used 12 fewer overhead views across the 32 interventions but took 1.09 s longer in aggregate to return the first simulation steps. On layout 9 with full depth A saved a view, then lost placement on withdrawal step 1 and recovered on step 2. B held throughout. On unmodified inputs both solved 16/16 with 13 stable placements and zero extra views.

**What can 16 overhead images buy?** Pick Height, Wait, Refit or Add from the first detection. A deterministic rule must choose the same branch in each pair. Only Add succeeded with depth still missing, so every pair of wins costs two overhead images. Even an optimal fixed choice on these records solves at most **8/16 pairs** or **24/32 trials**. A solves 16 pairs and 32 trials. These are bounds on the four recorded options at this budget.

**Does camera choice require the fit result?** In an offline check, we kept A’s single-candidate trigger but switched to Add if the second depth array contained any zero. Otherwise we used Refit. The recorded branches matched A’s command sequences on all 60 inputs. The 18 Refit cases still needed a fit to locate the target. Run `python3 -IBS pairedview/depthchange.py` from the report archive to check this explanation.

Four separate support changes produced empty lists under both interventions. Invoking Add in those cases recovered the same two stove placements in each condition. Refit also restored the two on full inputs and neither on local inputs. Both cookie-box targets lacked the support cue. These 368 development executions represent 20 layouts. Extract the [report archive](../docs/paper/AirDive-TR-sources.zip) and run `python3 -IBS pairedview/check.py` to reproduce the counts.

### Does changing the mask actually hide the rim?

[Inspect all 20 new layouts](https://modaxiansheng.github.io/AirDive/replays.html#matchedDepth). We fixed the first detection and matched the number of missing depth samples within each of 5,120 image subsets. A later check found that the preset drawer band contained just **3 of 3,729** visible rim samples. It stopped at 213 mm, below the fitted rim near 215 mm. The separate band on changed supports contained **296 of 296**. These counts refer to visible contours estimated from the original image.

| Policy on 16 drawer layouts | Stable trials | Stable under both masks | Overhead views | Sum of first-step return times |
|---|---:|---:|---:|---:|
| A · Refit feedback | 28/32 | 12/16 | 0 | 11.99 s |
| Any missing depth | 28/32 | 14/16 | 32 | 17.81 s |
| Always refit | 28/32 | 12/16 | 0 | 12.06 s |

A recovered every masked drawer target by refitting. Its four losses during withdrawal occurred on four layouts. The zero rule lost both placements on two layouts. The difference in joint stability was −12.5 percentage points (conservative 95% interval −47.1 to +23.4, paired exact p = 0.50). On original drawer images A solved 16/16 with 15 stable placements.

On the **four changed supports**, A stopped on all eight masked inputs because no candidate triggered a refit. Always looking overhead recovered both stove layouts under both masks. Forcing a refit after deleting the band lifted the wrong bowl twice on the cookie box. These failures distinguish a missing command from a wrong action.

A never called the overhead camera, leaving zero opportunities to test how it would allocate a single view between the two masks. An offline rule dropping the check after refitting reproduced its commands on all 60 inputs. The 420 development runs add no benchmark credit. Run `python3 -IBS matcheddepth/check.py` in the [report archive](../docs/paper/AirDive-TR-sources.zip) to check the records.

**Which inputs prompt a switch?** Keep A’s first test. Request an overhead view if less than 75% of the initially missing depth returns. Across three studies this replay matches the recorded commands on 72/72, 60/60 and 60/60 inputs. Only 89 inputs reached the decision. Every request had zero restoration and every successful insertion had at least 79%. The 75% threshold was fixed for the last study only.

**Two wrong lifts.** On eight empty lists, going straight to Add costs eight views for four stable placements. Replaying Refit first and going overhead only when it cannot insert a candidate costs four views for four stable placements and two wrong lifts. In both errors a feasible rival had a smaller height error but lacked the support cue. Stopping on this conflict removes the two errors in hindsight. It never fires in the earlier studies. Run `python3 -IBS matcheddepth/transfer.py` in the report archive to check these replays and the view budgets.

### Which recovered placements survive withdrawal?

[Inspect 16 new layouts](https://modaxiansheng.github.io/AirDive/replays.html#rimChoice). Moving the drawer mask to 205–220 mm left **85 of 2,779** visible rim samples. Removing depth outside that band first left **2,463**. The two masks matched both area and edge recovery rates within each layout.

**Online runs.** A looked overhead when refitting failed to add a candidate. The two 75% rules lifted the wrong bowl on layouts 1, 2 and 10 with the band masked. A placed all three with one extra view each. Only 1 and 10 held through withdrawal. Each layout below must pass both masks. Views count all 32 masked inputs, including eight with no initial candidate where A stopped.

| Policy | Native success | Stable withdrawal | Overhead views |
|---|---:|---:|---:|
| A · Refit feedback | 12/16 | 10/16 | 3 |
| Area · Region recovery | 9/16 | 8/16 | 0 |
| Edge · Edge recovery | 9/16 | 9/16 | 16 |
| Add · Always look overhead | 14/16 | 11/16 | 32 |

Against Area, paired exact p = 0.25 for native success and 0.50 for stability. On unmodified images A never requested a view.

**Offline replay.** Given A’s view quota for each pair, only three pairs allowed a choice. Assigning the view to the input with fewer visible points 45–60 mm above the nominal support matched A’s commands on 32/32 masked inputs. The replay requires both inputs and the quota in advance. Whether refit feedback adds value over a single-image rule remains open. Run `python3 -IBS rim/check.py` in the [report archive](../docs/paper/AirDive-TR-sources.zip) to verify these development results.

**What if the quota is unknown?** Order all 24 drawer inputs by visible point count. The three that need a different view rank 7th, 9th and 10th. A threshold that buys views for the smallest counts needs ten views to cover all three. At a budget of three, it solves at most **9/12 pairs**. Even choosing a single interval after seeing the outcomes solves at most **11/12**. A solved **12/12**. This compares specific rules on these recorded branches.

**A two-count counterexample.** Keep A’s first trigger and choose Add when at least 75% of the missing edge depths return and there are at most 460 visible points near rim height. Otherwise use Refit on triggered inputs. The edge test reverses Edge’s inequality. In hindsight this rule matches A on **48/48 command sequences**, including controls. No paired image or quota is needed. The cutoffs were selected with access to the outcomes. We then froze the rule for the independent comparison below. Run `python3 -IBS rim/allocation.py` to reproduce the bounds.

### Where did each policy spend its two extra views?

[Explore 16 independent layouts](https://modaxiansheng.github.io/AirDive/replays.html#viewSwap). We fixed the two-count rule before screening these layouts. The earlier 16 helped design the rule and contribute no scores here. Layout numbers restart at 1. We ran both policies independently on the original image and two matched depth masks per layout. Their commands matched on **46/48** inputs. Each requested **two overhead views**, all with the band masked.

| New layout | Refit feedback (A) | Fixed rule | What changed |
|---|---|---|---|
| 3 · Object S5 | Refit | Overhead | Both placements held. Refitting alone found the target. |
| 5 · Object S5 | Refit → overhead | Overhead | Both placed the target, lost placement on withdrawal step 2 and recovered by the final frame. |
| 10 · Language S5 | Refit → overhead | Refit | A found the drawer target and stayed stable. The fixed rule lifted the wrong bowl. |

**Only layout 10 changed either outcome.** Requiring success under both masks gives **11/16 vs. 10/16** (A vs. fixed). Requiring stability throughout withdrawal gives **10/16 vs. 9/16**. For each endpoint the paired difference is +6.25 percentage points (conservative 95% interval −23.93 to +37.93, exact two-sided *p* = 1.00). One reversal cannot establish a general advantage.

Both policies issued no commands on the eight masked inputs with changed supports. Those four layouts remain in the denominator. On unmodified images both placed 16/16 and held 13/16. These development runs add no benchmark credit. Run `python3 -IBS heldout/check.py` in the [report archive](../docs/paper/AirDive-TR-sources.zip) to reproduce the comparison.

**Did the right bowl stay in place?** On original depth maps from four earlier panels the controller refit 1/36, 2/20, 0/20 and 0/16 times. It reproduced every command stream of always refitting. All three changes from choosing by height corrected a wrong lift on the same drawer task. Only one placement survived withdrawal. Always looking overhead changed the commands on those three inputs but left all verdicts unchanged.

On the later 16 original images only one reached the decision. Both rules lost placement at the first withdrawal step and passed again on the final frame. A separate overhead run remained stable. With only one trigger, a fixed number of requests leaves no choice of where to spend them. Run `python3 -IBS unmodified/check.py` in the report archive for both checks.

**Which goal sets the budget?** Fix the trigger and allow any monotone decision on the two counts, with either direction for each. On these recorded branches avoiding both wrong lifts requires at least six views. Matching the ten stable pairs alone takes three views without truncation. Choosing a nonmonotone interval in hindsight can match the two requests. The replay for layout 10 uses the observed overhead outcome after a failed refit. We did not independently execute a direct overhead request there.

**What does the second fit add?** In five studies, counting the proposed points before checking support reproduces the camera choices on 23/23, 34/34, 32/32, 24/24 and 19/19 triggered inputs. This leaves open whether the support check has an independent effect on requesting an image. Run `python3 -IBS heldout/frontier.py` from the full report archive.

### Can moving one view improve stability and cost a correct lift?

[Move one view between layouts 4 and 9](https://modaxiansheng.github.io/AirDive/replays.html#viewTrade). This is a retrospective exchange of recorded branches. Each layout needs both Full and Local to pass. Reassigning the request from 4 Local to 9 Full changes **16 native and 13 stable pairs** to **15 native and 14 stable** at the same 16 views. It accepts one wrong lift.

| Decision | What could the alternative change? |
|---|---|
| 21 requests on one drawer task | Refitting alone lifted the wrong bowl on all 21 inputs. Refitting followed by an overhead view solved all 21. Seventeen placements remained stable. On the 20 with a direct overhead run, skipping the refit left the commands unchanged. |
| 85 other inputs that triggered a fit | Direct overhead changed all 85 command sequences relative to Refit. Both passed every native test. Stability favored Refit on six, overhead on five and tied on 74. |
| 34 natural disagreements with a distinct retry | Eight succeeded either way, 20 only by continuing and six neither way. The other six disagreements had no observed alternative. |

The first two rows describe individual inputs across four controlled panels. On 72 layouts, only 21 had a request in any of the four phrase-by-depth configurations. Only the original instructions were executed. On those inputs, two singleton lists reproduced all requests. Against a rule that also sees the second depth array, one of 16 held-out layouts favored AirDive at two views each. Neither requested a view on the unmodified inputs there.

Run `python3 -IBS information/check.py` in the [report sources](https://modaxiansheng.github.io/AirDive/paper/AirDive-TR-sources.zip) to check both comparisons and the equal-budget exchange.

### Where would two extra views help?

[Try all 496 allocations](https://modaxiansheng.github.io/AirDive/replays.html#twoViews) on the 16 drawer layouts in the matched depth study. AirDive used no extra views, with stable placement on **28/32 inputs** and under both masks on **12/16 layouts**. Looking overhead on 9 Off and 11 Off raises those counts to **30 and 14**. Choosing 6 Off and 13 Band lowers the input count to **26** but leaves **12** stable layouts. The other mask already failed on those two layouts. Every allocation scores **32/32** on both the native test and the final frame. This replay recombines recorded branches from `matcheddepth/trials.csv` in hindsight.

### Why did 50 overhead requests change?

[Compare the two instructions](https://modaxiansheng.github.io/AirDive/replays.html#supportSwap). We replayed **288 paired inputs** from 108 layouts across five studies. We held each image fixed and changed only the named support. A single feasible candidate with a height error above 12 mm triggers a refit.

| Which instruction triggered a refit? | Pairs | Overhead requests |
|---|---:|---:|
| Original only | 132 | 43 |
| Reversed only | 7 | 7 |
| Neither | 149 | 0 |
| Both | 0 | 0 |

**With the fitted count fixed, the initial trigger explains all 50 changes.** Both rules require a second fit. A requests a view when it cannot add a unique candidate. Count requests one when the refit yields fewer than two proposals before filtering. They agreed in both directions on every pair. These inputs cannot isolate a separate effect of the later support check on requests.

The only bowl left on single detections was always on the cabinet. In hindsight, requesting a view if both lists contain one point and the source phrase omits the cabinet reproduces all 288 original decisions and 288 reversed replays. This rule still requires the second fit.

#### Can both instructions share one visual support flag?

[Inspect pair 121](https://modaxiansheng.github.io/AirDive/replays.html#supportUnion). For each refit point, take the **OR** of its two visual support checks. Use that flag for both instructions, keeping each instruction’s height and feasibility tests. The winner must still be new and beat any runner-up by more than 3 mm.

| Offline replay | Result |
|---|---:|
| Within 12 mm of both target heights | 57/495 records |
| Different visual flags among those 57 | 0/57 |
| Eligibility checks reproduced with OR | 990/990 |
| Insertion decisions reproduced with OR | 576/576 |

Whenever the visual flags differed, the point already failed the height test for the instruction with no visual support. The 495 records reuse fitted points across conditions and cannot be counted as independent samples.

A stopped on all 39 inputs with no initial candidates. Forcing a refit outside the trigger revealed **13 of 39** pairs where changing the instruction flipped insertion. Sharing the flag preserved all 13 flips. On pair 121 the supported point missed the cookie box height by 13.41 mm and the stove height by just 1.41 mm. Only the stove instruction admitted it.

**Removing the visual check** changed 0 of 139 insertion decisions at the trigger and **30/78** on the forced refits of empty lists. Nine correct insertions appeared. Eight correct and thirteen incorrect insertions disappeared. Separate flags were unnecessary on these records. The shared rule still uses the instruction and both visual checks.

This offline replay adds no simulation runs, robot trials or success scores. Run `python3 -IBS overlap/check.py` in the [report archive](../docs/paper/AirDive-TR-sources.zip), then `overlap/remove.py`, `overlap/factor.py` and `overlap/union.py` with the same options.

### Two cameras agree. Why keep going empty?

[![The same missed grasp leads to two different failures](../docs/figures/alignment.png)](https://modaxiansheng.github.io/AirDive/replays.html#anchorCheck)

All six policies solve the same 8/8 nominal and 7/8 outward-shifted grasps at both 220 and 300 steps on eight screened layouts. At the miss, two views agree within **0.624 mm**, yet their midpoint lies **18.872 mm** from the original source in the horizontal plane. Both centers must lie outside the 15 mm limit. The gripper alarm fires but the visual check does not confirm the miss. A direct retry without another image stops at 0.610 opening, below 0.80. In a separate four-layout test, a 25 mm shallower grasp still lifts the bowl every time and never calls for another attempt.

**What happens after a deliberate miss?** In a separate test we raised the first grasp by 45 mm. All eight control starts succeed without the shift. Under the shift, no-retry policies solve 0/8. Using the original center for a retry solves **4/8**. A policy that checks two views and updates the center solves **3/8**, despite attempting five retries. Only one paired outcome differs. These are the same layouts at 220 and 300 steps.

| Start | Clearance from original estimate | Clearance after review | Outcome |
|---|---:|---:|---|
| 3 | 100.043 mm | 99.884 mm | Direct retry succeeds. The updated center blocks the retry. |
| 7 | 99.980 mm | 100.087 mm | Review allows a retry. The descent misses its waypoint. |
| 8 | 99.662 mm | 100.074 mm | Review allows a retry. The descent misses its waypoint. |

Changing the clearance threshold by 0.5 mm in either direction removes all three disagreements on this test in offline replay. The policies also differ in whether they require visual confirmation. This comparison cannot separate the two changes or establish superiority. The matching random arm reviewed all eight shifted starts. All observations here are development diagnostics.

[Try changing the position tolerance](https://modaxiansheng.github.io/AirDive/replays.html#anchorCheck). The display evaluates one inequality on a recorded example. It predicts no new outcome.

### Does the placement survive withdrawal?

On eight new layouts we crossed the center used for clearance and descent with a requirement that vision confirm the miss. All four policies processed identical views at the decision. We froze native scores, then opened the gripper, lifted the hand and held it clear for a separate 32-step check.

| New shallow grasps | Native | Continuous | Final |
|---|---:|---:|---:|
| Original center | 4/8 | 3/8 | 4/8 |
| Original center with confirmation | 4/8 | 3/8 | 4/8 |
| Updated center | 4/8 | 4/8 | 4/8 |
| Updated center with confirmation | 4/8 | 4/8 | 4/8 |

The [step-by-step record](https://modaxiansheng.github.io/AirDive/replays.html#withdrawal) shows the only difference. On layout 3 both original-center policies briefly lost the task predicate at step 3 and regained it at step 4. Requiring confirmation removed one failed retry with either center. No native outcome changed.

On the earlier eight shallow layouts, updating the center blocked one successful retry under both confirmation rules. On the selected radial miss, the gripper reached 0.80 opening on step nine. A direct retry then succeeded at step 182. Widening the visual tolerance from 15 to 32 mm permitted recovery at step 187. None of eight further layouts triggered review under a 24 mm radial shift. These are development diagnostics. The [report source](../docs/paper/AirDive-TR-sources.zip) includes the paired tables and checks in `crossed/` and `relocate/`.

### Was there time to recover?

On 735 archived lifts, two alarms disagree 40 times. A rule based on absolute finger opening stays silent while a rule based on its change fires. Eleven of the 40 episodes fail. **Nine of those failures have only 112–114 steps left.** With a 120-step reserve, 31 episodes meet the time requirement and 29 of those already succeed.

A controller that changes only eligible disagreements can therefore recover at most two of these failures. Both occur under Object perturbations, on Spatial tasks 5 and 8. In the reproduced runs the robot picked up the wrong bowl in both cases. [Vary the reserve](https://modaxiansheng.github.io/AirDive/replays.html#retryBudget) to see which failures remain eligible. Run the report's reserve/check.py to recompute the counts from lift/lift.csv.

### Did another look rescue a placement?

Across the [40 alarm disagreements](https://modaxiansheng.github.io/AirDive/replays.html#naturalLifts), requiring visual confirmation preserved 20 successes relative to retrying directly. **Continuing without a retry gave the same 29 successes as confirmation and used 80 fewer images.** The time control waited for the duration of visual review on the same start before retrying without images.

| Policy on the same 40 starts | Native | Continuous | Final | Extra images |
|---|---:|---:|---:|---:|
| Continue | 29 | 24 | 29 | 0 |
| Direct retry | 9 | 5 | 10 | 0 |
| Time control | 9 | 5 | 10 | 0 |
| Confirm with two views | 29 | 24 | 29 | 80 |

Eleven of the twenty differences come from Spatial task 10. Giving the four tasks equal weight yields a 47.36 percentage point advantage over direct retry and zero over continuation. The four policies also agree on 31 matched controls (30 native successes). In the 40 disagreements, eight failures lifted neither bowl and three lifted a distractor. With a 112-step reserve and a low-opening alarm, five direct retries and three visually confirmed retries began across the eight empty lifts. None reached a second closure.

On twelve new layouts of familiar tasks, five policies issued the same commands and solved 11/12. These diagnostics earn no benchmark credit. The 32-step withdrawal check cannot change native scores. The [report source](../docs/paper/AirDive-TR-sources.zip) includes the tables and replay/check.py for 376 executions and 690 comparisons on 83 layouts. The historical reference combines Original phase readings and a same-start Joint trace. Only the latter recorded individual commands.

### Stopping an empty transfer

We compared five schedules on eight layouts, each with a normal trial and a forced opening during lift or transport. All eight failed the original region or drift screen. These are diagnostics. A supplementary contact and drift screen retained seven.

| Policy | Additional frames | Continued without target | Later issued release | Solved |
|---|---:|---:|---:|---:|
| Both checkpoints | 40 | 0 | 0 | 8/24 |
| Lift only | 24 | 8 | 8 | 8/24 |
| No new view | 0 | 16 | 16 | 8/24 |
| State alarm | 16 | 0 | 0 | 8/24 |
| Random at the same quota | 16 | 9 | 5 | 8/24 |

All successes occurred without a fault. A gripper opening above 0.18 alone reproduces all 40 check decisions. In 735 unmodified lifts by the Original controller, that threshold and an absolute opening change above 0.09 disagree 40 times. Of those 40 trials, 29 ultimately succeeded. The [interactive comparison](https://modaxiansheng.github.io/AirDive/replays.html#faultComparison) also reports the seven-layout subset.

**Can the robot retry?** On three separate forced misses, review alone solved none. A single retry recovered one placement by step 220. Under a 300-step diagnostic limit a second placement completed at step 225. The third start missed a 100 mm clearance check by 0.61 mm. The same three starts appear at both limits.

[![Measured hand path, RGB-D evidence and outcome of LIBERO-Plus pair 12](../docs/figures/overview.png)](../docs/figures/overview.png)

**Two names for one can.** At step 15 the detector already had a position for “alphabet soup”. The instruction requested tomato sauce. AirDive checked the exposed lid and side in the same frame and added a tomato sauce entry just **0.521 mm** from the earlier horizontal estimate. The hand approached at step 16 and the simulator returned success at step 159. The line shows measured hand positions.

An offline check across three recoveries found the same **1,007** side and lid samples at both estimates. These measurements compare estimates without a ground-truth pose. Dispatch also changed, so a separate test would be needed to isolate the effect of changing only the name. [Inspect all 12 layouts](https://modaxiansheng.github.io/AirDive/replays.html#vision).

## How does AirDive compare with other systems?

On **LIBERO Base**, Joint reaches 95.25% across 2,000 starts. [EVA, §IV-A](https://arxiv.org/html/2612.09399v1) reports 89.75% without training on LIBERO demonstrations. AirDive’s largest margin is on Goal (95.0% vs. 83.8%). [Unitas, Table 1](https://arxiv.org/html/2610.12099v1) reports 99.8% after training on standard LIBERO demonstrations.

On **LIBERO-PRO**, six conditions cover 30 tasks under position and task changes, with 50 starts per task and change. The table shows **position / task success (%)** and the equal-weight mean of all six published rates. We used existing AirDive records and published results for other systems. We did not rerun them.

| System | Object | Goal | Spatial | Mean |
| --- | ---: | ---: | ---: | ---: |
| [K9D-v2, Table 3](https://arxiv.org/html/2612.08663v1) | 100 / 100 | 98.8 / 93 | 96.6 / 97 | 97.57% |
| [RoboFoundry, Table 4](https://arxiv.org/html/2609.32862) | 96 / 98 | 88 / 86 | 92 / 91.5 | 91.92% |
| **[AirDive Joint](../results/checkpoint/pro-joint.csv)** | **87.2 / 97.8** | **71.6 / 78.6** | **84.8 / 96.6** | **86.10%** |
| [EVA · Opus 5.5, Table II](https://arxiv.org/html/2612.09399v1) | 91.6 / 98.2 | 71.4 / 80 | 72.6 / 85.4 | 83.20% |
| [EVA · Qwen3.5-4B, Table II](https://arxiv.org/html/2612.09399v1) | 70.4 / 71.4 | 32.4 / 33.4 | 54.4 / 65.2 | 54.53% |

**Spatial tasks explain the +2.90 pp difference from EVA with Opus 5.5** (2,583 vs. 2,496 successes in 3,000 starts). Joint solves 907/1,000 Spatial starts against EVA’s reported 790, offsetting deficits of 24 on Object and six on Goal. Joint exceeds EVA with Qwen3.5-4B in all six conditions (+31.57 pp overall). AirDive uses this model for skill ranking with simulator depth. EVA uses it for pose planning with FoundationStereo depth. RoboFoundry evolves its programs from the first scored rollout. K9D-v2 computes plans offline. These system differences prevent attributing the gaps to a single mechanism.

- **Four PRO perturbations.** Across all 8,000 shared task and start indices, Joint solves 6,483 and [K9D-v2](https://github.com/Aarav-111/Humanoid-Operating-System/tree/main/Benchmarks/LIBERO-PRO/K9D-v2) solves 7,511. Only Joint succeeds on 170 indices and only K9D-v2 on 1,198. The same index does not guarantee identical observations.
- **[EmboDive 27B](https://github.com/yanglei18/EmboDive)** [reports](https://github.com/yanglei18/EmboDive/blob/f96f2e5fd1b59612189674348385152980548333/embodive/benchmarks/catalog.json) 58/80 on Base (scaled80) and 108/160 on PRO (full160). AirDive solves 73/80 and 127/160 on tasks matched by instruction and initial-state index. Base uses states 0 and 1 per task. PRO uses state 0 per task and perturbation. Settled-state hashes agree on 58/80 and 116/160 inputs respectively. These runs lack a common timing protocol.

### Who does best on the hardest Spatial tasks?

For **Spatial Task**, sort each system’s ten success rates separately. A rank can refer to different tasks. This avoids assuming that RoboFoundry’s parent labels identify the same changed instructions. AirDive and K9D-v2 each cover 50 starts per task. RoboFoundry rates are printed percentages.

| Mean of the lowest rates | AirDive Joint | RoboFoundry | K9D-v2 |
| --- | ---: | ---: | ---: |
| Lowest one | **92.0%** | 88.0% | 76.0% |
| Lowest four | **93.0%** | 88.0% | 92.5% |
| Lowest five | 93.2% | 88.0% | **94.0%** |
| All ten | 96.6% | 91.5% | **97.0%** |

AirDive exceeds RoboFoundry at all ten ranks. It leads K9D-v2 for the lowest one through four rates. At four, a single success over 200 starts separates them. K9D-v2 leads from five through ten. We chose these summaries after inspecting the results. [See all ten means and the 30 Position comparisons](../docs/figures/frontier.png).

- **S0 · Which bowl?** AirDive solves 46/50 against K9D-v2’s 38/50. The ranker orders skills. When the instruction excludes the bowl between the dishes, the bowl skill can select the rim farthest from their midpoint.
- **S3, S4 and S7 · Cabinet top.** AirDive solves 140/150 against 150/150. All ten failures begin waypoint progress within 81 ms but reach the 220-step limit. Nine stop during release and one during retraction.
- **Six remaining tasks.** Both solve 297/300. Overall AirDive solves 483/500 against 485/500. AirDive Original and Joint agree on all 500 outcomes. [Inspect the matched indices and cabinet timing](../docs/figures/spatial.png).

### Does skill order decide which bowl to pick?

[![The two orders select the same bowl skill. Finger opening after lift separates six cabinet failures, but the signal misses most failures across Spatial tasks.](../docs/figures/readout.png)](../docs/figures/readout.png)

**Change only the order.** We revisited all 452 inputs that used a ranking in Base and an early PRO sample. AirDive Original took the ranked path again on 451. With hold steps fixed, replaying scores in place of the registry order changed the sequence of attempts in all **451 pairs**. The preview found **307** starts with no proposal and **144** with one. No preview returned multiple candidates. Selections and recorded traces matched, including 396 pairs with actions and 55 empty pairs. Each order solved **64/451**.

**Follow the negated instruction.** In the 18 S0 pairs within those 451, the fixed order tried groceries first and score replay tried a compound skill first. Both declined. Each order then chose the bowl skill. Each order solved **16/18** and all **2,448** aligned steps matched. The relation rule stayed fixed. Its effect needs a separate test with the same scene, opposite requests and labeled bowls.

**Change only the wait.** With order fixed, removing hold steps on the 238 inputs with waits changed success from **48/238 to 51/238**, with seven gains and four losses. These local simulations matched settled states within pairs. The states differed from the historical runs. We used no live inference or wall-clock pacing.

**Check what moved.** In 57 archived cabinet lifts from Original, every hand reached within 6.86 mm of its target. The six failures still had 112–114 steps left. All six had an opening below 0.03 of the 80 mm finger span after lift. None of the 51 successes did. Across all 735 Spatial lifts in the archive, including these 57, that cutoff flagged eight failures and zero successes but missed **58 of 66 failures**. Sixteen additional starts ended before lifting. We chose the cutoff retrospectively. The readings cannot establish whether the bowl moved with the hand.

**Would position error alone suffice?** The 36-step grasp limit flags 16 failures and 25 successes among 113 cabinet transfers. With the same task-level quotas, the smallest openings after lift capture 12 failures. All four extra detections come from Position 9. Across 735 lifts, the 41 largest grasp errors capture **17 failures**, including all 16 flagged on the cabinet. These retrospective rankings measure coverage. They do not measure recovery.

[![How grasp error, finger opening and the support relate to outcomes in 735 lifts.](../docs/figures/support.png)](https://modaxiansheng.github.io/AirDive/replays.html#sourceReview)

**Check the external logs.** RoboFoundry can revise skills between scored trials. K9D-v2 rechecks a grasp during execution. On the ten S0 indices solved only by Joint, K9D-v2 reported six completed plans without goal attainment, three exhausted budgets and one unsuccessful grasp. Two other indices favored K9D-v2. The records cannot identify the first bowl touched. On the upper drawer, all 35 K9D-v2 failures exhausted the budget. Joint solved 24 of these indices and failed on 13 that K9D-v2 solved. The two systems ran separately under their own sensing and control protocols.

### Which wins appeared in the new controller?

Of **404 new successes** for Joint over Original on LIBERO-PRO, K9D-v2 also solved 371. Of the other **33**, **23** involved putting an object into an upper drawer. Original already solved 137 of the 170 indices where Joint succeeded and K9D-v2 failed. All three Position leads over both references below were already present in Original, with identical verdicts on 146 successes and four failures.

[Goal 3](https://modaxiansheng.github.io/AirDive/replays.html#drawerStudy) is the only one of 40 parent tasks to move from behind K9D-v2 to ahead when summing the four changes. Counts are native successes over 50 starts per change.

| Upper drawer | Original | Joint | K9D-v2 | Joint gains on indices K9D-v2 missed |
| --- | ---: | ---: | ---: | ---: |
| Semantic | 46 | 46 | 49 | 0 |
| Object · larger bowl | 0 | **34** | 25 | 17 |
| Position | 50 | 50 | 50 | 0 |
| Task · cream cheese packet | 0 | **46** | 41 | 6 |
| Total / 200 | 96 | **176** | 165 | **23** |

- **Larger bowl.** Original issued no task command. Joint checked the rim and handle geometry and issued a task command on 45 starts. Eleven ended unsuccessfully at the lift. All 34 native successes occurred during placement, before a release command. Stable placement remains unverified.
- **Cream cheese packet.** Original stopped after 106 steps on all 50 starts. Joint checked pull distance and gripper opening and located the packet again. It succeeded 46 times during release. Three descents and one lift stalled.

On all 80 drawer gains, Joint requested a ranking and dispatched the unique RGB-D match without using the order. The two programs differ in several routines. The indexed counts cannot isolate the contribution of each check. For K9D-v2 we matched the task, instruction and start index. Camera observations and settled states may differ. RoboFoundry supplies percentages, with Task changes aligned only by parent. [Download the data and offline checks](https://modaxiansheng.github.io/AirDive/paper/AirDive-evidence.zip) and run `python3 -IBS AirDive-Evidence/report/versions/check.py` after extracting.

### Why do task wins and mean success disagree?

Under **Position** changes, AirDive has a higher success rate than RoboFoundry on **19 of 30 tasks**, ties on one and trails on ten. The mean is **81.20%** for AirDive, **92.00%** for RoboFoundry and **98.47%** for K9D-v2. With all 30 tasks in the denominator, AirDive’s four zero-success tasks contribute −11.93 percentage points to the gap with RoboFoundry. The other 26 contribute +1.13 points, leaving a **10.80-point deficit**.

The first three rows cover every task on which AirDive exceeds both systems. The last four cover every task it fails on all 50 starts. We match base task descriptions to the Position columns in [RoboFoundry, Tables 10–12](https://arxiv.org/html/2609.32862). We retain its published percentages without privileged poses and give counts for AirDive and [K9D-v2](https://arxiv.org/html/2612.08663v1).

| Position task | AirDive | RoboFoundry | K9D-v2 | Last recorded stage on the four zero-success tasks |
| --- | ---: | ---: | ---: | --- |
| Goal 0 · Open the middle drawer | 50/50 | 71% | 49/50 | — |
| Spatial 1 · Bowl beside the ramekin to plate | 47/50 | 89% | 45/50 | — |
| Spatial 4 · Bowl in the upper drawer to plate | 49/50 | 88% | 38/50 | — |
| Object 2 · Salad dressing to basket | 0/50 | 100% | 50/50 | 50 stalled while lowering the hand |
| Goal 1 · Bowl to stove | 0/50 | 99% | 50/50 | 50 stalled during transport |
| Goal 5 · Push plate to front of stove | 0/50 | 71% | 45/50 | 29 stalls in the table-touch phase, 21 in the plate-slide phase |
| Spatial 3 · Bowl on the cookie box to plate | 0/50 | 88% | 50/50 | 36 stalled while lowering the hand, 10 on approach, 4 ended in the retraction phase without success |

On the four zero-success tasks, AirDive made waypoint progress on all 200 starts. The controller recorded a stall on **196/200**. Only **2/200** reached the step limit. K9D-v2 solved **195/200** at the corresponding indices. These observations locate the final recorded stage. Identifying the cause requires controlled interventions, since an earlier mistake can surface later in a trajectory.

### Can one task explain the Spatial lead?

| Spatial change | AirDive | EVA · Opus 5.5 | Extra successes | Minimum after dropping one shared task |
| --- | ---: | ---: | ---: | ---: |
| Position | 424/500 | 363/500 | +61 | +11 over 450 starts |
| Task | 483/500 | 427/500 | +56 | +6 over 450 starts |
| Both | **907/1,000** | **790/1,000** | **+117** | **+17 over 900 starts** |

Each task contributes at most 50 successes per condition. Removing any one task from both systems can erase at most 100 of the 117 extra successes. These are conservative bounds from EVA’s aggregate rates. We have no individual EVA trials.

The [K9D-v2 comparison](../docs/paper/AirDive-TR-sources.zip) illustrates the opposite case. AirDive leads in one of 16 suite and perturbation combinations, Spatial under semantic changes (486/500 vs. 469/500). Only AirDive succeeds on 25 indices and only K9D-v2 on eight. Removing task 4, the largest contributor (50/50 vs. 29/50), reverses the result to 436/450 vs. 440/450. See `cross/indices.csv` inside the archive.

**Does early motion advance the task?** [AirDive’s logs](../results/checkpoint/pro-joint.csv) show 315/500 Spatial position starts and 474/500 Spatial task starts with at least 1 mm of progress toward an active waypoint within 100 ms of policy entry and eventual success (789/1,000). In the same two Object conditions, 925/1,000 starts show 1 mm of hand motion by that deadline and eventual success, yet none meet the progress deadline.

Separately, **861/1,000** Spatial starts succeed without using the returned skill order for dispatch. Every start requests a ranking. This count overlaps the timing analysis and cannot estimate performance with the model disabled.

**Which decision changed?** Two [development panels](../results/paired-ranking.json) cover 24 distinct starts. Keeping the model request but fixing the skill order changed the sequence on 16 starts. It changed the selected skill on none, including cases where both controllers exhausted the list. The command sequence differed once. With no request, eight command sequences differed. All three variants succeeded on the same 11 starts. These inputs cannot establish that the model is dispensable on unseen tasks.

The [evidence download](../docs/paper/AirDive-evidence.zip) contains three new checks under `report/`. Run `python3 -IBS order/check.py` there for the ranking controls, `python3 -IBS selection/check.py` for the 160 groups and task removal bounds, and `python3 -IBS feedback/check.py` for a separate four-run RoboDojo timing diagnosis. The latter compares event times within each trace. Initial RGB images differed across runs.

## What changed within AirDive?

| Native task success | Original | AirDive Joint | Change | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Base](../docs/base-comparison.md) · 2,000 starts | 1,843 (92.15%) | **1,905 (95.25%)** | **+3.10 pp** | 65 | 3 |
| [PRO](../docs/checkpoint.md) · 8,000 starts | 6,082 (76.03%) | **6,483 (81.04%)** | **+5.01 pp** | 404 | 3 |

Each comparison pairs the simulator’s verdicts by input. A gain is a failure under Original and a success under Joint. A loss is the reverse. Changes are in percentage points (pp). We matched instructions, settled states and step budgets. The original recordings cannot establish pixel equality. Development included benchmark examples, so these results do not measure transfer to unseen tasks.

## Where does Joint improve?

**Object changes account for 195 of the 401 additional PRO successes.** Each perturbation covers 40 tasks with 50 starts per task. Seven tasks improved on balance across perturbations. The other 33 had unchanged success counts.

| PRO perturbation | Original | AirDive Joint | Change | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Language | 1,833 (91.65%) | 1,910 (95.50%) | +3.85 pp | 78 | 1 |
| Object | 1,206 (60.30%) | **1,401 (70.05%)** | **+9.75 pp** | 195 | 0 |
| Swap | 1,513 (75.65%) | 1,546 (77.30%) | +1.65 pp | 35 | 2 |
| Task | 1,530 (76.50%) | 1,626 (81.30%) | +4.80 pp | 96 | 0 |

[Compare all 40 tasks](https://modaxiansheng.github.io/AirDive/archive.html#pro-run) · [Base pairs](../results/base-paired.csv) · [PRO pairs](../results/checkpoint/pro-joint.csv) · [Controller implementation and setup](../docs/joint-libero.md)

**LIBERO-Plus.** On a separate [LIBERO-Plus development panel](../results/plus-completion.md), Q4 solved **227/280 (81.07%)** and Joint solved **164/280 (58.57%)** on the same starts. Joint gained two and lost 65 relative to Q4. The 12-layout recovery experiment below is a separate comparison.

**Joint vs. Replay.** On Base, Joint’s first-motion P95 was **101.83 ms**. [Replay](../docs/replay.md) solved 1,906/2,000 (95.30%) with a **74.72 ms** first-motion P95. Its waypoint-progress P95 increased by 16.72 ms. Clearing the camera view can move the hand before it advances toward the task.

## Reading guide

This guide follows the [December 21 draft](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf), whose sections and appendices hold the studies described on this page. The [current paper](https://modaxiansheng.github.io/AirDive/paper/AirDive.pdf) has a different structure. The draft derives the value of extra views from the actions they enable. The technical report traces grasp selection, camera calls and feedback through withdrawal.

[Browse all sections and appendices](https://modaxiansheng.github.io/AirDive/replays.html#paper-guide) · [Technical report](https://modaxiansheng.github.io/AirDive/paper/AirDive-TR.pdf) · [Evidence](https://modaxiansheng.github.io/AirDive/paper/AirDive-evidence.zip)

| Where to start | What to look for |
| --- | --- |
| [Main text](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=section.1) | [AirDive](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=section.3), [drawer observations](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=section.4), [feedback and retry](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=section.5), [target identification](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=section.6), [using the first image](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=section.7), [transfer across tasks](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=section.8) |
| [Appendices A–F](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.A) | Timing protocol, camera checks, development inputs, reproduction and repairs |
| [Appendices G–L](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.G) | Wrist pose, decisions, execution conditions, deadlines and progress |
| [Appendices M–P](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.M) | Visual evidence, isolated edits, action matching and release |
| [Appendix Q](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.Q) | The original 24 runs and the direction check after a blocked approach |
| [Appendix R](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.R) | A separate 12-run follow-up on packing and mug hanging |
| [Appendix S](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.S) | Action criteria across controllers and limits on attributing outcomes to a mechanism |
| [Appendix T](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.T) | When can equal numbers of views distinguish two policies? |
| [Appendix U](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.U) | Five-capability bounds and first motion on the stopped RoboDojo run |
| [Appendix V](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.V) | Camera budgets, crossed instructions and distinct retry commands |
| [Appendix W](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.W) | Exact success curves and placement stability at a fixed observation budget |
| [Appendix X](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.X) | Bounds for randomized monotone camera selection using two visibility statistics |
| [Appendix Y](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.Y) | Tray manipulation with the skill fixed, on ten familiar and twenty new layouts |
| [Appendix Z](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#nameddest=appendix.Z) | Allocating tray views across 36 new starts and changing release height on 24 further layouts |
| [Page 114](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#page=114) | Allocating the next five views and comparing stability per input and per layout |
| [Page 115](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#page=115) | Predicting camera requests on new panels and stopping at a quota in the recorded order |
| [Page 116](https://modaxiansheng.github.io/AirDive/paper/AirDive-20261221.pdf#page=116) | Comparing continuation with each distinct retry after lifting |

The [four-page summary](https://github.com/modaxiansheng/AirDive/blob/171202d10383ad1a0b21bcd45999bbae59728682/docs/paper/AirDive.pdf) is an archived draft.

## When can the robot recover the requested object?

[Explore 12 paired layouts](https://modaxiansheng.github.io/AirDive/replays.html#vision) with recorded simulator images and measured hand trajectories.

AirDive checks what the camera supports before choosing the next robot action. In two familiar LIBERO-Plus tasks the recovery branch checks the same frame when one requested object is missing from the list. It tests candidates outside a detected basket. It checks the geometry of a butter packet or the side and lid of a sauce can. The controller can then dispatch a grasp without updating the frozen model.

| Paired layouts | Existing localizer | With recovery |
| --- | ---: | ---: |
| Butter | 2/6 | 5/6 |
| Tomato sauce | 0/6 | 3/6 |
| Total | 2/12 | 8/12 |

In all six recoveries the first 15 commands, step-15 RGB-D image and calibration, and four ranking scores matched within each pair. A stopped without a usable skill. B approached at step 16 and eventually succeeded. On the other six layouts the full command sequences matched, including four failures. No recovered can required a different grasp angle.

**Which perturbations benefit?** On the 280-start development panel, 13 entries pass the text filter and share four source states. With the same saved ranks for both runs, adding recovery raises success from 3/13 to 7/13. Only the four gains change commands. They come from three source states. Seven separate controls, one per perturbation, keep all commands and both policies solve 5/7. The report archive includes the pairs in `information/plus.csv` and a standard-library check in `information/check.py`.

**Could one fixed point reproduce the approach commands?** The three butter recoveries shared the same planar target, which also matched an earlier estimate. The two most distant tomato sauce targets were 85.152 mm apart. By the triangle inequality, any fixed point on the table must lie at least **42.576 mm** from one of them. Their midpoint attains this bound across all three can targets. This comparison concerns recorded commands alone. It cannot establish grasp accuracy or predict whether a fixed grasp would succeed.

The December 21 draft and the technical report come with [paper sources](https://modaxiansheng.github.io/AirDive/paper/AirDive-sources.zip), [report sources](https://modaxiansheng.github.io/AirDive/paper/AirDive-TR-sources.zip) and [code and data](https://modaxiansheng.github.io/AirDive/paper/AirDive-study.zip). The [archived source](../reproduction/AirDive_ICML2027.tex) and checks below preserve an earlier response study.

## When can the controller decide before the ranker replies?

[![How AirDive checks a visible target, verifies a waypoint and observes the scene again after opening a drawer](../docs/figures/method.png)](../docs/figures/method.png)

In a [separate LIBERO Goal timing study](../results/first-action-abba.csv), we selected six starts with prior waits and ran each in A–B–B–A order. A waited for the ranking. B checked once and used a fixed skill order while the reply was pending. The first target matched within all six groups, although skill order and the first task command differed between versions. B decided before the reply in all 12 trials and issued its first task command before the reply in only three.

| Across the six starts | Wait (A) | Check once (B) |
| --- | ---: | ---: |
| Neutral hold steps, total | 37 | 0 |
| Progress by 100 ms and eventual success | 0/12 | 10/12 |
| Eventual success | 10/12 | 10/12 |

[Explore the timing records](https://modaxiansheng.github.io/AirDive/dispatch.html) or [check the counts](../scripts/verify_action_abba.py). Progress means the hand moved at least 1 mm closer to an active waypoint, timed from policy entry. Matching targets were observed after the runs. They cannot guarantee the same choice on a new input.

## What happens when the hand stops short?

[Inspect the eight laptop approaches](https://modaxiansheng.github.io/AirDive/replays.html#descent). The intended next move was 30 mm straight down. The left hand missed the high waypoint on every attempt. In standard runs **A1 and B2**, reaching the next target from the recorded endpoint required exactly the same displacement at the recorded precision, **190.264 mm sideways and 73.031 mm down**.

A tried the descent, met another block and closed without a hold. B checked the direction, opened the gripper and requested home. We counted **48 vs 5 steps** after the high move and before the first left-arm home request. Both failed, with scores of 20 and 0. On the randomized layout this interval was 47 vs 5 steps, yet the mean full episode took **746.5 steps for A and 776 for B**.

When an unreached approach reports a block or an inverse kinematics error, B checks the displacement from the returned hand position to the next target. It exits the lid routine if forward travel is nonpositive or sideways travel exceeds forward travel. All four B runs logged this exit. The same geometric test would reject all four A approaches offline.

### Original 24 runs on six familiar RoboDojo inputs

The original 24 runs used four fresh resets per input in alternating ABBA and BAAB orders. A ran the original program. B changed one behavior specific to the task. These counts exclude the separate 12-run follow-up. All 24 showed measured feedback within five seconds (P95 2.090 s).

| Native success | A | B | Total |
| --- | ---: | ---: | ---: |
| Packing | 0/4 | 0/4 | 0/8 |
| Laptop storage | 0/4 | 0/4 | 0/8 |
| Language sorting | 2/2 | 2/2 | 4/4 |
| Equation solving | 2/2 | 1/2 | 3/4 |
| All inputs | 4/12 | 3/12 | 7/24 |

**Zero of six blocks passed the strict reset check.** Each had four different head-camera RGB digests and nine matching reset fields. The counts are descriptive. They cannot identify a causal effect. The first 16 runs have original receipts. Only audit records were available for the last eight.

### What does a blocked move mean in the original packing runs?

On the standard packing layout each version scored 25 and 50 once apiece. The first six state-changing requests matched. The seventh, a hover over the shoe, already differed before the edited retreat.

On the randomized packing layout, 27 moves with the gripper commanded closed had an opening command as the next state-changing request on the same arm. Of 12 moves marked blocked, four reached the target and eight fell short. All 15 unblocked moves reached it. With steps remaining, the controller flags a move as blocked when the hand ends more than 5 mm from the planned endpoint. Arrival allows up to 10 mm and 5° of error relative to the requested pose. Both conditions can hold.

[Inspect the four brush placements](https://modaxiansheng.github.io/AirDive/replays.html#brush). The controller used hand position to choose the opening width after each descent. It sent the open command without requiring arrival. The first three stopped 17.81, 16.78 and 16.48 mm from the target. The fourth reached it with 0.87 mm of position error and still scored zero. Only run 1 met both conditions after reclosure. The controller reported a hold and the measured width exceeded 6 mm. These observations cannot identify why the tasks failed.

The controller’s initial RGB images differed at 15.60% of pixels between the two A runs and 17.33% between the two B runs. The reset records contain only image digests. These percentages compare the later controller frames across runs.

The six Plus gains above followed matching images and commands. The timing and RoboDojo studies tested different changes. We report them separately and did not evaluate a combined controller.

### A separate 12-run development follow-up

We revisited both packing layouts and added one randomized mug-hanging input. All 12 runs moved within five seconds (P95 3.981 s). One finished successfully. Letters label programs within each task in this follow-up. Each digit gives the corresponding native verdict in execution order (1 = success).

| Input | Order | Verdicts | First motion (ms) |
| --- | :---: | :---: | ---: |
| Standard packing | CBWR | 0100 | 1928–1974 |
| Randomized packing | RWBC | 0000 | 1909–2313 |
| Randomized mug hanging | ABBA | 0000 | 3870–4041 |

On standard packing, B, W and R reached a retreat target. Only B completed the task. All four mug trials scored 15 points and failed. Each group had four different reset RGB digests and four different controller RGB digests. The other nine reset fields matched. No group qualified for a strict comparison. Reused layouts and different tasks preclude pooling these counts with the original 24 or ranking the programs.

### What can the program know before a result arrives?

A fixed first target can still lead to different joint commands. To justify skipping a computation, specify the output that must stay unchanged and check every possible value of the missing input. For example, the mug-rack search scores a pose by `edge + 0.3 × min(contrast, 5)`. If `edge + 1.5` falls strictly below the best score, this pose cannot win. A tie is evaluated. [Try the score bound](https://modaxiansheng.github.io/AirDive/replays.html#score-example).

An independent check on 8,000 synthetic triples preserves both the winning index and score. This check covers the capped term alone. The development implementation also crops images and uses a tighter numerical test. We have no closed-loop gain to report for this change.

### Check the decision records

From the repository root, extract the [evidence archive](../docs/paper/AirDive-evidence.zip) and run the checks with Python 3.10 or later. The scripts use the standard library and run offline.

~~~sh
python3 -m zipfile -e docs/paper/AirDive-evidence.zip .
python3 -IBS AirDive-Evidence/check.py
python3 -IBS AirDive-Evidence/report/decisions.py
python3 -IBS AirDive-Evidence/report/transitions.py
python3 -IBS AirDive-Evidence/report/repeats/check.py
python3 -IBS AirDive-Evidence/report/lid/check.py
~~~

The decision check reports the smallest worst-case distance for a fixed target and counts the events that preceded the ranking. The transition check examines the packing and timing records. The last two scripts check the original 24 runs and reconstruct the eight laptop approaches, respectively. The `report/waiting` and `report/packing` directories contain the underlying tables and protocol notes.

In a separate pickup study all four runs responded within five seconds and failed. The first C and B responses took 1.776 and 1.747 seconds. C reached its lift target within 0.6 mm. At step 101, with 99 steps left, three wrist queries returned no detection. The reset images differed. A later pickup retained an earlier hold flag through five unsuccessful searches and three empty closures. In a separate toolbox study all four attempts responded within two seconds and all failed. Neither development block contributes to the full evaluation.

## How soon does the robot move?

**Can a controller meet a five-second deadline while the robot is still waiting?** In one mug-hanging trial the controller sent its first command at 0.511 s. That command stayed below the displacement threshold. The target crossed the threshold at 4.940 s, but matching feedback arrived at **5.248 s**. The simulator recorded failure after 678 steps. [Follow the three timestamps](../reproduction/timeline/README.md) in this separate diagnostic.

In a separate RoboDojo study, AirDive measures command dispatch, target change and observed feedback on one clock, then checks the eventual task verdict. The study uses fixed task programs and a frozen vision model. It runs without an online language planner.

[![Each column tracks one development input. Runs A, B and P had 28, 30 and 33 early responses that ended in success.](../resources/responses.svg)](../reproduction/README.md)

[Run on CPU](#run-on-cpu) · [Read the results](#read-the-results) · [Connect a controller](#connect-a-controller) · [Project layout](#project-layout) · [Earlier work](#earlier-work) · [Citation](#citation)

## What changes at the deadline?

The [paired analysis](../reproduction/PAIRS.md) separates a change in the set of timely inputs from a change in outcomes on the inputs that remain timely. At five seconds, the first revision gains two joint successes through entries alone. The next revision gains three on the same 52 timely inputs. B leads P by two at two seconds, while P leads by three at five seconds.

In a separate [2,000-pair LIBERO comparison](../docs/replay.md), first-motion P95 fell by 27.11 ms while waypoint-progress P95 rose by 16.72 ms. The two benchmarks use different endpoints and clocks. The [archived TeX](../reproduction/AirDive_ICML2027.tex) stays unchanged so its original checks remain reproducible.

### A separate 20-run development study

On five RoboDojo tasks, each controller ran twice per nominal layout. A is the local reference and B uses one edit specific to each task. These letters apply only to this study. First feedback before five seconds rose from **6/10 to 10/10**. Timely successes rose from **0/10 to 4/10**, while eventual success stayed at **4/10** in both versions. Median time to first feedback fell from 2.907 to 1.950 seconds. The 95th percentile fell from 53.962 to 2.141 seconds. With ten runs per version, each percentile estimate depends on the two slowest runs.

[![Execution order, feedback time and verdict for all 20 development runs](../docs/figures/block.png)](../docs/figures/block.png)

Only the tile game and conveyor task succeeded, twice per version. All twelve toolbox, pickup and packing attempts responded in time and failed. Within each of the five blocks, all four reset RGB images differed, as did the four RGB images at controller entry. No block supports a strictly paired comparison. The 20 runs contribute **zero benchmark starts**.

## Run on CPU

Run these commands from the root of the study checkout with Python 3.10 or later. The checks use the standard library and bundled records. They work offline without model weights, a simulator or a GPU.

To verify the paired Base and PRO records and the completed Plus panel, run

```sh
python3 -m scripts.base_pairs results/base-paired.csv
python3 -m scripts.pro_pairs
python3 -m scripts.verify_plus_completion
```

For the earlier response study and timing examples, run

```sh
python3 -IBS reproduction/check.py --tex reproduction/AirDive_ICML2027.tex --csv table1
python3 -IBS reproduction/comparison/check.py --csv transitions
python3 -IBS examples/first_motion.py
python3 -IBS scripts/paired_deadlines.py
```

The first command verifies the archived response study and prints its Table 1. The second counts changes on the same starts. The third runs a **synthetic** two-coordinate example. Its first target change occurs at 0.31 s. The wrong coordinate moves in step 2, so only step 3 registers a response, at 0.60 s. The fourth reproduces the threshold sweep and both LIBERO endpoints.

To browse locally, open [docs/index.html](../docs/index.html) in a browser, or serve the project directory and visit [localhost](http://127.0.0.1:8060/docs/).

```sh
python3 -m http.server 8060 --bind 127.0.0.1
```

The [reproduction guide](../reproduction/README.md) maps the archived response study to files and checks. The extracts support recalculating reported numbers. Running the robot again also requires the simulator, assets, programs, model weights and execution environment.

## Read the results

The A and B labels below refer to RoboDojo controller revisions, independent of the Plus comparison above.

Each run uses the **same 54 development inputs**, one per RoboDojo configuration. The five capability groups have different sizes. The last column gives each group equal weight.

| Run | Feedback before 5 s | Observed P95 | Early feedback **and** success | Eventual success | Five-group mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · original | 48/54 | 5.893 s | 28/54 | 31/54 | 63.33% |
| B · revised | 52/54 | 4.228 s | 30/54 | 32/54 | 59.17% |
| P · parallel | 52/54 | 4.286 s | 33/54 | 35/54 | 63.33% |

- **Why count feedback?** A dispatched every first command before five seconds. Five responses arrived late and one never qualified. The missing response counts against the deadline. Only the 53 measured times enter A's P95.
- **Why keep both success measures?** B solved one more input than A. Gains concentrated in the largest group, while two smaller groups lost successes. The [equal-weight mean fell](../reproduction/comparison/README.md).
- **Why inspect the tail?** In P, all 19 failures followed early feedback. Both late episodes succeeded. The [26 inputs assigned to the cluster](../reproduction/parallel/README.md) had a P95 of 26.235 s. The [same split on a single GPU](../reproduction/allocation/README.md) also produced a large gap, so task assignment matters.

**What delayed the two late responses in P?** The four intervals below partition elapsed time through the first matching feedback. A hold step keeps every target below its change threshold.

| Task | To dispatch | Inside hold steps | Gaps before target change | Change to feedback | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tile game | 0.333 s | 29.177 s (120 steps) | 3.583 s | 0.251 s | 33.344 s |
| Conveyor matching | 1.634 s | 48.171 s (192 steps) | 2.543 s | 0.268 s | 52.617 s |

The intervals are rounded separately. Hold steps include simulation and observation work. Their duration cannot tell us how much time a different controller could save.

The [6,300-episode protocol](../reproduction/protocol/README.md) requires a separate evaluation across three seeds. These development outcomes contribute no scores to that run. [Historical records](../reproduction/history/README.md) match at least 4,214 roster entries. Repeated inputs and task-specific code limit claims about transfer to unseen tasks. B and P also differ in execution and task code, so the comparison cannot isolate one optimization.

## Connect a controller

### Measure your own simulation trace

The [CPU example](../examples/first_motion.py) accepts synchronized low-level targets and feedback. Start a monotonic clock when the warm session is created, after setup and the first observation. Use that clock for all timestamps. Record dispatch before entering the wrapper, target-check time before testing the command, and feedback time immediately after the simulator returns.

```python
from examples.first_motion import Step, first_motion

sample = Step(dispatch_s=0.1, change_check_s=0.11, feedback_s=0.33,
              command=(0.004, 0.8), observation=(0.003, 0.7))
event = first_motion(reset_command=(0.0, 0.8), reset_observation=(0.0, 0.7),
                     thresholds=(0.001, 0.01), steps=[sample])
print(event.feedback_s, event.before(5))  # 0.33 True
```

For two arms, provide six joints in radians and one normalized gripper opening per arm, always in the same order. Repeat the threshold pattern `[0.001] * 6 + [0.01]` for each arm. Pass the gripper target and its independently measured reset opening as separate references. Both displacements must reach threshold on the same coordinate in the same step. A response says nothing about contact or progress toward the goal. Retain the simulator's verdict separately.

### Run the fixed-program adapter

The [setup guide](../docs/setup.md) covers simulation dependencies. The [fixed-program guide](../docs/lean-fixed.md) specifies the pinned PyRUA-Lean checkout, program checks and segmentation provider. With an initialized RoboDojo adapter and a compatible local segmentation client, a caller can run one episode as follows.

```python
from pathlib import Path
from airdive_lean.fixed import run_fixed

def evaluate(adapter, lean_root, segmenter, output):
    programs = Path(lean_root) / "integrations/xpolicylab/PyRUA_RSI/programs"
    try:
        result = run_fixed(adapter, adapter.reset(), output,
                           programs=programs, segmenter=segmenter)
        return result["native"]["success"]
    finally:
        adapter.close()
```

Use a fresh output path. The adapter checks the program against the [manifest](../airdive_lean/fixed_manifest.json), passes RGB and robot state to the fixed code, and checks the native step count and verdict. The [bridge](../airdive_lean/bridge.py) retains client targets and encoder readings. Keep external waits bounded. This public interface illustrates how to integrate a simulator. The study includes additional revisions and timing instrumentation. A call to `run_fixed` alone cannot regenerate all three runs.

For an online model callback, see the [separate RGB-D pilot](../docs/lean-rgbd.md). Its inputs and controller differ from the fixed-program study.

## Project layout

| Location | What to look for |
| --- | --- |
| [airdive_joint/](../airdive_joint) | LIBERO controllers, skill dispatch and recovery routines |
| [reproduction/](../reproduction/README.md) | Matched events, verdicts, manuscript snapshot and offline checks |
| [examples/](../examples/first_motion.py) | Standalone first-motion detector with a synthetic trace |
| [airdive_lean/](../airdive_lean/fixed.py) | Fixed-program host, feedback bridge and session logic |
| [airdive/adapters/](../airdive/adapters) | Simulation interfaces for RoboDojo, LIBERO and RoboTwin |
| [scripts/](../scripts) · [configs/](../configs) | Evaluation entry points, fixed schedules and data exports |
| [results/](../results) · [docs/](../docs) | Historical records, interactive views and protocols |
| [tests/](../tests) | Controller, data and measurement checks |

Check the plotted values, the historical replay and the standalone detector from the repository root. The last command requires pytest.

```sh
python3 scripts/build_study.py --check
python3 -m scripts.response_map --check
python3 -m scripts.check_base_replay
python3 -m pytest -q tests/test_first_motion_example.py tests/test_base_replay.py
```

## Earlier work

The [interactive archive](https://modaxiansheng.github.io/AirDive/archive.html) and [benchmark history](../docs/benchmark-history.md) preserve earlier controller families, sample sizes, device settings, unsuccessful trials and limitations. Their clocks differ from the RoboDojo response measure above.

| Explore | What the records show |
| --- | --- |
| [LIBERO Base replay](../docs/replay.md) · [4,000 rows](../results/base-replay.csv) | On 2,000 paired starts, first-motion P95 fell from 101.83 to 74.72 ms while task-progress P95 rose from 1.52 to 1.54 s. Replay solved 1,906 starts. |
| [LIBERO-PRO](../docs/joint-libero.md) · [Joint records](../results/checkpoint/pro-joint.csv) | Joint solved 6,483 of 8,000 episodes. |
| [LIBERO-Plus](../docs/plus-panels.md) · [paired inputs](../results/plus-completion.md) | Joint and the Q4 controller solved 164 and 227 of the same 280 starts. |
| [RoboTwin 2.0](../docs/robotwin.md) · [RoboCasa](../docs/checkpoint.md) · [early RoboDojo experiments](../results/dojo-extensions.md) | Screened layouts, partial coverage and task-specific diagnostics remain separate. |

## Citation

The paper is a working draft. Cite the software snapshot with its commit identifier using [CITATION.cff](../CITATION.cff). The repository credits [PyRUA-Lean and PyRUA-RSI](../docs/lean-fixed.md) for their robot interface and task programs.

AirDive code uses [Apache-2.0](../LICENSE). [NOTICE](../NOTICE) and the [dependency guide](../docs/models.md) describe external software and weights. The manuscript, model weights, simulator assets and third-party task materials retain their own terms.

[Contributing](../CONTRIBUTING.md) · [Reporting a security issue](../SECURITY.md)
