# Final results, December 2026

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

Higher rates than those in the last column have been published for five rows. LIBERO has 99.90 from [LaST-R1](https://arxiv.org/abs/2604.28192), LIBERO-Plus 99.4 and RoboCasa365 atomic 93.6 from [InteractVLA + RSI](https://arxiv.org/abs/2611.22584), RoboTwin 2.0 96.80 and RoboDojo 85.00 from [HexaShell](https://hexafuture.ai/blog/hexashell-universal/assets/HexaShell-Universal-20261104.pdf). See Table 72 of the [30 December preprint](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261230.pdf#page=55).

Sources: [EVA](https://arxiv.org/abs/2612.09399) · [RAX](https://arxiv.org/abs/2610.22496) · [PyRUA-Coder](https://arxiv.org/abs/2612.17172) · [K9D-v2](https://arxiv.org/abs/2612.08663) · [PyRUA-Lean](https://arxiv.org/abs/2610.01939) · [RACaP](https://arxiv.org/abs/2609.29394) · [RLinf-VLA](https://arxiv.org/abs/2510.06710) · [RALLY](https://arxiv.org/abs/2611.37676) · [Motubrain 2.0](https://huggingface.co/GensPI/Motubrain2.0-LIBERO-Plus) · [Auriga](https://arxiv.org/abs/2611.01112) · [PyRUA-RSI](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/ef8fe6c570445f99156707b451555f14b755f1d0/integrations/xpolicylab/evaluation/robodojo_summary_rsi.md).

- The controllers differ between benchmarks. All run skill programs on calibrated RGB-D with frozen models. We developed the skills with AI coding agents. On RoboDojo we adapted the PyRUA-RSI programs. Development used scored tasks or starts on every benchmark.
- Inputs, training and episode counts differ between systems.
- **LIBERO-PRO.** The 0.4-point difference from PyRUA-Coder is not significant (p ≈ 0.78).
- **LIBERO-Plus.** The controller receives metric depth and the true pose of a displaced camera.
- **RoboTwin 2.0** skills were developed on these 250 public starts. The official protocol uses 100 starts per task. The 16-win difference from PyRUA-Lean is unpaired (p ≈ 0.11). The trained policy Noe-0-Preview reaches 87.44% in the randomized setting on the [official leaderboard](https://robotwin-platform.github.io/leaderboard), read on 25 December 2026.
- **RoboCasa365** uses the Target50 tasks of version 1.0.1, 250 starts in all. Earlier versions ran on the same starts, and we saw their results during development. The atomic margin over PyRUA-Lean is within sampling error (p ≈ 0.63). OpenRUA reports 61.1% on atomic tasks and 26.3% and 28.1% on seen and unseen composite tasks.
- **RoboDojo.** Of the 54 programs, 34 come unchanged from PyRUA-RSI and 20 are modified. Their authors report 82.82% and 80.73% on two seeds. All 118 unresolved starts count as failures. The pooled fraction is 3,844/6,300 = 61.02%. The [official leaderboard](https://robodojo-benchmark.com/LeaderBoard) averages agents over four capabilities, without Open. HexaShell reaches 87.52% there (read on 25 December 2026), and AirDive's rate over the same four is 63.66%.

## Files

| File | Contents |
|---|---|
| [scores.csv](scores.csv) | The table above |
| [libero-plus.csv](libero-plus.csv) | Successes by suite and perturbation |
| [robotwin.csv](robotwin.csv) | Wins out of five for each task, for the final and preceding controllers |
| [robodojo.csv](robodojo.csv) | Successes, failures and unresolved starts by capability |
| [updates.csv](updates.csv) | Successes gained and lost when each controller replaced its predecessor |

`python3 -IBS results/final/check.py` recomputes the scores from these counts. The controllers and the outcome of every start for LIBERO-Plus, RoboTwin 2.0, RoboCasa365 and RoboDojo are in [controllers](../../controllers/README.md). The main packages hold the LIBERO and LIBERO-PRO controller, with its per-episode records in `results/`.
