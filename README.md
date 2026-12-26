<p align="center"><a href="https://modaxiansheng.github.io/AirDive/"><img src="docs/img/airdive-hero.png" width="100%" alt="AirDive. An overhead view corrects 32 failures for Local and 4 for Joint across the same 48 requests. The two selected targets in this scene are 108.2 mm apart."></a></p>

<h1 align="center">AirDive: When Do Corrective Schedules Transfer Across Robot Policies?</h1>

<p align="center">
  <a href="https://modaxiansheng.github.io/AirDive/"><strong>Interactive study</strong></a> ·
  <a href="https://modaxiansheng.github.io/AirDive/papers/AirDive_ICML2027.pdf">Paper + appendix</a> ·
  <a href="https://modaxiansheng.github.io/AirDive/papers/AirDive_TR.pdf">Technical report</a> ·
  <a href="https://modaxiansheng.github.io/AirDive/papers/AirDive_Archive.pdf">Research archive</a> ·
  <a href="https://www.modelscope.ai/models/songziying/AirDive">ModelScope</a> ·
  <a href="#reproduce">Reproduce</a>
</p>

A robot sees two cans and has to pick up the soup. Local calls both cans soup and picks the sauce. Joint compares the two lids and picks the soup. Across 48 requests from 12 resets, an overhead view corrects **32 failures for Local and four for Joint**. [Replay both grasps](https://modaxiansheng.github.io/AirDive/#paired-grasps).

When a robot has time to look again on only a few requests, can a new policy reuse the old policy’s choices? AirDive runs each policy with and without a correction from the same simulated starts. A **schedule** assigns the correction to requests within a fixed budget.

[![First views and paired corrections. The same two-view budget can give Local a 4 to 3 lead over Green or a 4 to 4 tie.](docs/img/pipeline.png)](https://modaxiansheng.github.io/AirDive/#two-views)

*Four requests, two extra views, five seconds to succeed.* Give the views to A and C and Local leads Green 4 to 3. Move the view from A to B and both solve all four. [Try all six allocations →](https://modaxiansheng.github.io/AirDive/#allocations)

## What transfers?

| Exchange on held-out starts | Fewer successes per 100 | 95% interval |
|---|---:|---:|
| LIBERO-PRO · π0.5 and OpenVLA-OFT swap schedules | **13.9** | 6.8 to 21.4 |
| LIBERO-Plus · five policies, Look | **2.6** | 0.7 to 4.6 |
| LIBERO-Plus · five policies, Restart | **2.9** | 0.9 to 4.8 |
| LIBERO-Plus · pool the other four, Look | −0.7 | −2.9 to 1.4 |
| LIBERO-Plus · pool the other four, Restart | 1.0 | −1.2 to 3.4 |

Loss compares each policy’s own schedule with a schedule selected using another policy’s past gains. Intervals resample whole tasks. The pooled estimates show no detectable loss. [Explore every policy pair](https://modaxiansheng.github.io/AirDive/#exchange) or [check when a schedule can be shared](experiments/camera_schedules/README.md).

- **Look** takes an overhead image and moves the gripper above the target. We test both learned policies on the same 120 starts. Of 240 cases, they solve 91 without intervention, 124 when positioned using the first image and 129 with the overhead image.
- **Restart** opens the gripper and returns the arm to its usual start. It helps with 1.5 times the usual step limit. At the usual limit it lowers success, and the exchange loss is −0.1 (−0.4 to 0.2).

<details>
<summary>Study design, sensitivity checks and limits</summary>

On 27 LIBERO-PRO tasks, each policy chooses at most seven tasks on 12 past starts per task and scores on 18 others. Instructions naming a different object account for 12.8 of the 13.9 points. Geometry uses a separate grasp planner and is excluded from this two-policy average.

On 20 LIBERO-Plus tasks, the command stays fixed. Changing the layout or displacing the arm yields 40 groups. A policy chooses at most ten groups on eight past starts each and scores on ten others. All 20 ordered exchanges enter the mean. The loss is concentrated in displaced-arm starts. The original pair loses 2.2 (−0.8 to 5.6) with Look here.

Two policies are versions of OpenVLA-OFT. X-VLA missed the trial entry criterion and stayed in the study as planned. Only its schedules have a loss interval above zero as a source. Without X-VLA, mean loss is 2.0 (0.1 to 3.9) for Look and 1.8 (−0.1 to 3.8) for Restart. We planned pooling without a decision criterion. The comparison against borrowing was exploratory.

In an exploratory comparison with eight calibration pairs per group, pooling gains 1.95 (0.72 to 3.38) over borrowing for Look and 1.65 (0.78 to 2.58) for Restart. Each of four source policies supplies two pairs, sampled independently. The single source supplies eight. Starts can recur across sources.

A rule using only the first image gained 0.46 (−0.80 to 1.71) over an even allocation. We did not test its transfer. A ranking reversal seen in exploration did not recur for the pair fixed in advance.

[![Five policies with Look and Restart, including the pooled schedules and uncertainty intervals.](docs/img/five.png)](https://modaxiansheng.github.io/AirDive/img/five.png)

</details>

## Reproduce

From a checkout of this repository, run the offline recount with Bash and Python 3.10 or newer. It reads the recorded outcomes on CPU, checks their digests and prints the results. No packages, model weights, network access or simulator are needed.

```bash
bash reproduce_paper.sh
```

Use `bash reproduce_paper.sh --output airdive-report` to save the report in a new directory. [Reproduction guide](experiments/REPRODUCE.md) · [Input checksums](experiments/paper.sha256)

[LaTeX and figures for all three documents](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261226-sources.zip) · [PDF and source checksums](https://modaxiansheng.github.io/AirDive/papers/SHA256SUMS)

| Study | Records and code |
|---|---|
| [Two learned policies and Geometry](experiments/learned_policies) | 7,440 episodes, paired conditions and the LIBERO-PRO analysis |
| [Five learned policies](experiments/five_policies) | 10,800 scored episodes, with 720 trial runs and 200 repeat runs kept separate |
| [Schedules](experiments/camera_schedules) | Conditions for sharing, loss bounds, tied schedules and first-image controls |
| [Coverage](experiments/coverage) | Inputs and checks behind the seven benchmark scores |

**Running new episodes** requires the relevant simulators, assets, policy weights and task-specific setup. Start with the [controller guide](controllers/README.md), [LIBERO and PRO code](airdive_joint), [model guide](docs/models.md) and [ModelScope files](https://www.modelscope.ai/models/songziying/AirDive). The older [quick start](https://modaxiansheng.github.io/AirDive/quickstart.html) and `bash reproduce.sh` cover an earlier release.

## Seven simulation benchmarks

These results evaluate AirDive’s task programs separately from the schedule study. The programs use calibrated RGB-D, frozen models and hand-written skills. We trained no new weights. Development used scored tasks or starts on every benchmark.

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

Inputs, training and episode counts vary across systems. [Sources, stronger results and evaluation conditions](results/final/README.md) · [Per-task records](results/README.md)

- LIBERO-Plus uses simulator depth and the true camera pose. RoboTwin is a randomized development result on five starts per task. RoboCasa365 uses the Target50 subset.
- RoboDojo averages five capability rates equally. Pooling gives 61.02%. The 118 unresolved starts count as failures. Of 54 programs derived from PyRUA-RSI, 34 are unchanged.

[Watch the simulations](https://modaxiansheng.github.io/AirDive/#recordings) · [Explore all recordings and earlier studies](https://modaxiansheng.github.io/AirDive/replays.html) · [Archived study guide](docs/study-guide.md)

## Citation

```bibtex
@misc{airdive2026,
  title  = {AirDive: When Do Corrective Schedules Transfer Across Robot Policies?},
  author = {{AirDive Contributors}},
  year   = {2026},
  url    = {https://github.com/modaxiansheng/AirDive}
}
```

## Credits and license

AirDive code is released under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and the [dependency guide](docs/models.md). We thank the LIBERO, LIBERO-PRO, LIBERO-Plus, RoboTwin, RoboCasa, RoboDojo, RLinf and [PyRUA-Lean](docs/lean-fixed.md) contributors. External simulators, assets and policy weights retain their own licenses. The [RoboDojo](controllers/robodojo/NOTICE.pyrualean) and [RoboTwin](controllers/robotwin/NOTICE) notices identify upstream contributions.
