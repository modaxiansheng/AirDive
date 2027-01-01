<p align="center"><a href="https://modaxiansheng.github.io/AirDive/"><img src="docs/img/airdive-hero.png" width="100%" alt="AirDive. An overhead view corrects 32 failures for Local and 4 for Joint across the same 48 requests. The two selected targets in this scene are 108.2 mm apart."></a></p>

<h1 align="center">AirDive: Selective Corrections for Frozen Robot Policies</h1>

<p align="center">
  Ziying Song<sup>1,*</sup> &nbsp; Wanshui Gan<sup>2,*</sup> &nbsp; Lei Yang<sup>1,*</sup> &nbsp; Lin Liu<sup>3</sup> &nbsp; Zirui Li<sup>1</sup><br>
  Zhuoran Xu<sup>4</sup> &nbsp; Caiyan Jia<sup>5</sup> &nbsp; Chen Lv<sup>1,†</sup>
</p>

<p align="center">
  <sup>1</sup> Nanyang Technological University, Singapore &nbsp; <sup>2</sup> Shanghai Artificial Intelligence Laboratory<br>
  <sup>3</sup> Dalian University of Technology &nbsp; <sup>4</sup> PsiBot &nbsp; <sup>5</sup> Beijing Jiaotong University<br>
  <sup>*</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Correspondence to <a href="mailto:lyuchen@ntu.edu.sg">Chen Lv</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.47757"><strong>arXiv:2612.47757</strong></a> ·
  <a href="https://modaxiansheng.github.io/AirDive/papers/AirDive-20261230.pdf">PDF + appendix</a> ·
  <a href="https://modaxiansheng.github.io/AirDive/">Interactive study</a> ·
  <a href="https://www.modelscope.ai/models/songziying/AirDive">ModelScope</a> ·
  <a href="https://modaxiansheng.github.io/AirDive/papers/AirDive-20261230-numerical.zip">Numerical supplement</a> ·
  <a href="#reproduce">Reproduce</a> ·
  <a href="#citation">Cite</a>
</p>

**When should a robot take another look?** Moving the hand to see a target can spoil a grasp. AirDive tests each frozen policy with and without that move, then spends a fixed correction budget on the task groups that gain the most. No policy weights change.

On LIBERO-Plus Goal and Long, four policies average **61.2%** success with direct control, **56.1%** with the correction on every start and **69.9%** with AirDive. [Explore the comparison](https://modaxiansheng.github.io/AirDive/#selective-results). The motion matters too. On these tasks, returning the hand home on every start reaches **75.8%**. On LIBERO-PRO and 20 new tasks, reaching toward the target wins.

<details>
<summary>Abstract</summary>

A second view or a reach toward the target can rescue a frozen robot policy on one task and disrupt it on another. Which tasks deserve help also depends on the policy, so a list fitted to one policy can decide how it compares with another. We introduce AirDive, a training-free protocol that finds where a correction helps each policy and how this choice shapes a comparison. Our idea is to run each policy with and without the correction from the same start, rank tasks by rescues minus disruptions, and score every policy under its own list, a peer's and a shared one. On LIBERO-PRO, helping π0.5 on seven of 27 tasks raises success from 57.8% to 78.2%, above the 71.4% from helping on all 27. Its lead over OpenVLA-OFT is 23.5 points when both use OpenVLA-OFT's list and 51.2 when both use its own. The shift recurs from shared starts with new seeds. On 20 new tasks, swapping equal-length lists shifts the margin by 8.65 points on average. The motion matters too: a return home outscores a reach to the target on some tasks and trails it on others.

</details>

**Which tasks need a correction?** On 27 LIBERO-PRO tasks, π0.5 succeeds on **57.8%** of starts on its own. Looking down and reaching toward the target before every handoff raises success to **71.4%**. Applying that correction on just seven tasks reaches **78.2%**.

The choice of seven changes the comparison. When both policies use the list chosen for OpenVLA-OFT, π0.5 leads by **23.5 percentage points**. With the list chosen for π0.5, the lead grows to **51.2 points**. [Compare both lists](https://modaxiansheng.github.io/AirDive/#paper-result) · [Read the paper on GitHub](https://github.com/modaxiansheng/AirDive/blob/main/docs/papers/AirDive-20261230.pdf)

**Does the shift come back?** We ran the same test starts again with new policy seeds, now with both policies on shared starts. The choice of list moves the LIBERO-PRO lead by **27.57 points** (95% interval 13.37 to 42.39), against 27.78 in the first run. On 20 new tasks, swapping equal-length lists moves the lead by **9.28 points** on average over six policy pairs (5.41 to 13.53), against 8.65.

**What about published scores?** [MoHA](https://arxiv.org/abs/2611.27646), [SEAGym](https://arxiv.org/abs/2606.17546) and [PromptBridge](https://arxiv.org/abs/2512.01420) run several language or video models with an agent harness or a prompt fitted to one of them. From their printed scores, the lead moves toward that model in **21 of 22 comparisons**, and the leader changes in six. The subtractions are ours. [Paper, Appendix Z.8](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261230.pdf#page=168).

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

- **Look** takes an overhead image and moves the gripper above the target. We test both learned policies on the same 120 start indices. Of 240 cases, they solve 91 without intervention, 124 when positioned using the first image and 129 with the overhead image.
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

[**中文复现指南**](results/reproduction/README.md) · [**Offline bundle · 40.88 MB**](https://raw.githubusercontent.com/modaxiansheng/AirDive/main/results/reproduction/AirDive-Reproduction-20261229.zip) · [Per-start CSV](results/reproduction/starts.csv) · [Policy pairs](results/reproduction/policy_pairs.csv) · [Checksums](results/reproduction/SHA256SUMS)

The December 29 bundle checks all 31,330 scheduled starts across seven benchmarks, including the 160 composite kitchen starts in the appendix. It also joins 5,760 calibration and test branches by execution ID. After unpacking, run `python3 -IBS run.py --quick` in `AirDive-Reproduction`. With NumPy, `python3 -B run.py --output ../AirDive-report` rebuilds the tables and paired analyses of the 29 December preprint from recorded logs.

The [numerical supplement](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261230-numerical.zip) (5.2 MB) recomputes the main tables of the 30 December preprint and adds the second run and the published scores. Its README maps each file to its table. After unpacking, run `python3 -B verify.py` with NumPy in `numerical-review`.

[**逐步动作与计时**](results/provision-clear/README.md) · [All 5,760 numerical traces](https://github.com/modaxiansheng/AirDive/releases/tag/pc-traces-20261229) · [Branch index](results/provision-clear/traces.csv) · [ModelScope](https://www.modelscope.ai/models/songziying/AirDive/resolve/master/AirDive-PC-20261229.zh-CN.md)

The Provision/Clear supplement covers 2,880 paired starts from four frozen policies. The [CPU verifier](results/provision-clear/verify_traces.py) checks 2,177,502 task steps, 98,910 post-hit steps and 214,672 policy requests against the original ledgers. These trajectories belong to the paired study. The seven benchmark runs have their own per-start CSV above.

### Earlier offline packages

From a checkout of this repository, run the offline recount with Bash and Python 3.10 or newer. It reads the recorded outcomes on CPU, checks their digests and prints the results. No packages, model weights, network access or simulator are needed.

```bash
bash reproduce_paper.sh
```

Use `bash reproduce_paper.sh --output airdive-report` to save the report in a new directory. [Reproduction guide](experiments/REPRODUCE.md) · [Input checksums](experiments/paper.sha256)

[SHA-256 checksums](https://modaxiansheng.github.io/AirDive/papers/SHA256SUMS)

<details>
<summary>Earlier publications and downloads</summary>

29 December 2026 · [PDF](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261229.pdf) · [LaTeX](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261229-sources.zip) · [BibTeX](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261229.bib)

28 December 2026 · [PDF](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261228.pdf) · [LaTeX](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261228-sources.zip) · [BibTeX](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261228.bib)

[Previous paper and appendix](https://modaxiansheng.github.io/AirDive/papers/AirDive_ICML2027.pdf) · [Technical report](https://modaxiansheng.github.io/AirDive/papers/AirDive_TR.pdf) · [Research archive](https://modaxiansheng.github.io/AirDive/papers/AirDive_Archive.pdf) · [Previous LaTeX sources](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261226-sources.zip)

</details>

| Study | Records and code |
|---|---|
| [Two learned policies and Geometry](experiments/learned_policies) | 7,440 episodes, paired conditions and the LIBERO-PRO analysis |
| [Five learned policies](experiments/five_policies) | 10,800 scored episodes, with 720 trial runs and 200 repeat runs kept separate |
| [Schedules](experiments/camera_schedules) | Conditions for sharing, loss bounds, tied schedules and first-image controls |
| [Coverage](experiments/coverage) | Inputs and checks behind the seven benchmark scores |

**Running new episodes** requires the relevant simulators, assets, policy weights and task-specific setup. Start with the [controller guide](controllers/README.md), [LIBERO and PRO code](airdive_joint), [model guide](docs/models.md) and [ModelScope files](https://www.modelscope.ai/models/songziying/AirDive). The older [quick start](https://modaxiansheng.github.io/AirDive/quickstart.html) and `bash reproduce.sh` cover an earlier release.

## Seven simulation benchmarks

These results evaluate AirDive’s task programs separately from the schedule study. The programs use calibrated RGB-D, frozen models and scripted skills. We developed the skills with AI coding agents. On RoboDojo we adapted the PyRUA-RSI programs. We trained no new weights. Development used scored tasks or starts on every benchmark.

| Benchmark | Successes / starts | AirDive (%) | Reference (%) | Higher result (%) |
|---|---:|---:|---|---|
| LIBERO | 1,905/2,000 | **95.25** | 89.75 EVA | 99.90 LaST-R1 (demonstrations and RL) |
| LIBERO-PRO | 6,483/8,000 | **81.04** | 80.6 PyRUA-Coder (800 starts) | 93.89 K9D-v2 (same start indices) |
| LIBERO-90 | 4,197/4,500 | **93.27** | 54.4 RACaP (90 starts) | 98.12 RLinf-VLA (reinforcement learning) |
| LIBERO-Plus | 9,446/10,030 | **94.18** | 90.5 RALLY | 99.4 InteractVLA + RSI |
| RoboTwin 2.0 | 188/250 | **75.20** | 68.8 PyRUA-Lean | 96.80 HexaShell (15 starts per task) |
| RoboCasa365 atomic | 62/90 | **68.89** | 65.6 PyRUA-Lean | 93.6 InteractVLA + RSI |
| RoboCasa365 composite | 20/160 | **12.50** | 20.0 PyRUA-Lean | 62.5 Auriga |
| RoboDojo | 3,844/6,300 | **62.29** | 52.91 PyRUA-Lean RGB-D | 85.00 HexaShell |

Inputs, training and episode counts vary across systems. [Sources, stronger results and evaluation conditions](results/final/README.md) · [Per-task records](results/README.md)

- LIBERO-Plus uses simulator depth and the true camera pose. RoboTwin is a randomized development result on five starts per task. RoboCasa365 uses the Target50 subset.
- RoboDojo averages five capability rates equally. Pooling gives 61.02%. The 118 unresolved starts count as failures. Of 54 programs derived from PyRUA-RSI, 34 are unchanged.

[Watch the simulations](https://modaxiansheng.github.io/AirDive/#recordings) · [Explore all recordings and earlier studies](https://modaxiansheng.github.io/AirDive/replays.html) · [Archived study guide](docs/study-guide.md)

## Citation

[arXiv:2612.47757](https://arxiv.org/abs/2612.47757) · [DOI](https://doi.org/10.48550/arXiv.2612.47757) · [Download BibTeX](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261230.bib)

```bibtex
@misc{song2026airdive,
  title  = {{AirDive}: Selective Corrections for Frozen Robot Policies},
  author = {Song, Ziying and Gan, Wanshui and Yang, Lei and
            Liu, Lin and Li, Zirui and Xu, Zhuoran and
            Jia, Caiyan and Lv, Chen},
  year   = {2026},
  eprint = {2612.47757},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  doi    = {10.48550/arXiv.2612.47757},
  url    = {https://arxiv.org/abs/2612.47757}
}
```

## Credits and license

AirDive code is released under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and the [dependency guide](docs/models.md). We thank the LIBERO, LIBERO-PRO, LIBERO-Plus, RoboTwin, RoboCasa, RoboDojo, RLinf and [PyRUA-Lean](docs/lean-fixed.md) contributors. External simulators, assets and policy weights retain their own licenses. The [RoboDojo](controllers/robodojo/NOTICE.pyrualean) and [RoboTwin](controllers/robotwin/NOTICE) notices identify upstream contributions.
