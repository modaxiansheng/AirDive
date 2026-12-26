# Reproducing the AirDive results

Use Bash and Python 3.10 or newer. Start in the repository root or in the extracted recount bundle. The run reads recorded outcomes and uses only the Python standard library. It does not install packages, contact services, load weights or run a simulator.

```sh
bash reproduce_paper.sh
```

To check the inputs alone or to keep the report, use

```sh
bash reproduce_paper.sh --verify-only
bash reproduce_paper.sh --output air-results
(cd air-results && sha256sum -c SHA256SUMS)
```

Choose a new output directory under an existing folder. Set `PYTHON` to a Python executable if needed. The default invocation writes no files. A failure returns a nonzero status. The runner verifies the digest of `experiments/paper.sha256` and each input before running any analysis. The checksums guard against a mismatched or incomplete copy. The summaries in `published.tsv` and `results/final/` serve only as checks after the estimates are computed.

## Reading the output

An exchange loss is the change in successes per 100 held-out requests when a policy uses its own schedule instead of a borrowed one. A positive loss favors the policy's own schedule. A task receives a share of the corrective steps based on its calibration starts. A held-out start contributes a gain of +1 if correction rescues it, −1 if correction breaks it and 0 otherwise. Each directed exchange uses the receiving policy's gains. The intervals resample tasks, with the schedules held fixed for the main results.

| File in the output directory | Evidence and unit |
|---|---|
| `five_policies.tsv` | Checks against the five-policy results with the calculated values and underlying estimates. One row per claim, including repeated claims in different places. |
| `learned_policies.tsv` | Counts, exchange losses and task intervals for two learned policies and a geometric program. |
| `camera_schedules.tsv` | Value and descriptive transfer loss of the first-image rule, plus the comparison of two complete skill arms. |
| `coverage.tsv` | Historical counts, scores, pooled rates and missing or interrupted slots. One benchmark has two separately scored parts. |
| `report.txt` and `SHA256SUMS` | Terminal summary and output checksums. |

### Five learned policies on LIBERO-Plus

The study used 20 tasks with two changes each. It assigned 8 starts per group to calibration and 10 to evaluation. Pairing 720 starts with 5 policies and 3 branches gives **10,800** counted episodes. The main exchange losses are **2.6 [0.7, 4.6]** for Look and **2.9 [0.9, 4.8]** for Restart. The 720 trial episodes and 200 repeated episodes appear separately. The other 400 planned repeats were never run. The policies include two OpenVLA-OFT checkpoints. X-VLA missed the individual trial criterion and stayed in the analysis under the group rule. Excluding it gives 2.0 [0.1, 3.9] and 1.8 [−0.1, 3.8].

In the exploratory budget comparison, four other policies each contribute two paired starts per group. A single donor contributes eight. With independent draws across donors the pooled schedule gains **1.95 [0.72, 3.38]** and **1.65 [0.78, 2.58]** over borrowing. Requiring eight distinct starts gives 2.12 [0.86, 3.61] and 1.63 [0.77, 2.56]. Both use 400 draws and the same evaluation starts. See `experiments/five_policies/README.md` in the full source tree for the ordering, seeds and model provenance.

### Two learned policies on LIBERO-PRO

The 7,440 rows include 4,860 main episodes for π0.5, OpenVLA-OFT and Geometry, 1,620 feedback controls, 240 first-image controls and 720 repeats. The script rebuilds the episode roster from seed 20261226 and checks every ID and policy seed. Each of 27 tasks has 12 calibration and 18 disjoint held-out starts. Exchanging the two learned schedules loses **13.9 [6.8, 21.4]**. The Task variants account for 12.8 points of that loss.

For the 240 split-control starts, the learned policies solve **91** without correction, **124** with the target from the first image and **129** with an overhead image. This comparison isolates the added picture from the motion in the corrective step.

The primary 10,000 bootstrap draws use the frozen task order and seed 20261227. The separate exploratory analysis orders tasks by suite and index and uses equal-probability multinomial draws, seed 5 within Task and Position separately and seed 7 for the two image controls. Scene clustering and the borrowed-minus-even comparison use Python's `random.Random(1)`. The optional `python3 experiments/five_policies/rng.py` checks the standard-library generator against a local NumPy installation.

### First-image scheduling and skill controls

The camera study covers 1,200 starts, 3 controllers and 2 views, plus 360 repeat episodes. The primary test holds out 600 starts across 21 tasks. It resamples tasks within each benchmark, reuses the seed-5432024 multinomial draws across endpoints and uses the archived four-decimal summaries before display rounding. The rule gains **0.46 [−0.80, 1.71]**. Its interval includes zero, so the transfer loss of 0.42 [−0.36, 1.21] is descriptive. The terminal report also enumerates optimal choices in a separate 12-block example.

The skill control records 16,026 executions on 3,612 starts. Of 2,927 prior successes, forcing a choice loses 99 and permitting a decline loses 66. The two-sided exact McNemar test uses the 35 versus 2 discordant starts. The interval resamples 40 tasks, with 20,000 draws from seed 61. The comparison uses arms A, E and F, all complete. Three sparsely executed alternatives remain outside this comparison.

### Historical benchmark coverage

The seven benchmarks describe different systems and settings. **Do not average the rows into a single policy score.** Some rules were developed on benchmark starts. The five-policy scheduling study and the historical LIBERO-Plus run are separate evaluations.

| Benchmark | Source under the repository root | Scoring convention |
|---|---|---|
| LIBERO | `results/base-paired.csv` | Joint column over 40 × 50 starts. |
| LIBERO-PRO | `results/checkpoint/pro-joint.csv` | Joint controller across four types of change. |
| LIBERO-90 | `experiments/coverage/libero90.csv` | Final controller, all 90 × 50 starts. The earlier file under `checkpoint` is a different controller. |
| LIBERO-Plus | `controllers/libero_plus/data/` | Join the plan to outcomes by UID. All 10,030 variants count. The program uses simulator depth and camera pose. |
| RoboTwin 2.0 | `controllers/robotwin/results/episodes.csv` | Five public randomized starts for each of 50 tasks. P074 and P225 were interrupted and score zero. |
| RoboCasa365 | `controllers/robocasa365/outcomes.csv` | Target50, with 18 atomic and 32 composite tasks. CoffeeSetupMug replaces seed 4 with seed 6. |
| RoboDojo | `controllers/robodojo/outcomes.csv` and `inputs/roster6300.csv` there | 54 configurations covering 42 tasks. All 118 unresolved slots remain in the denominator with zero credit. The score is the mean of five capability rates, **62.29%**. The pooled rate is 3,844/6,300. |

The LIBERO-90 release keeps only `task,start,success` from the final 4,500-row evaluation export, one row per start in source order. The original CSV has SHA-256 `0035143cf463fdf94d8fcb939337d7bc97174c9987194fea10aa1f5a34fc0561`. Anyone with that export can check the projection using `cut -d, -f1,2,6 libero90.csv` after normalizing line endings.

## Scope and reuse

The recount verifies recorded outcomes, joins, schedule selection, resampling and reported arithmetic. It cannot verify that simulator images, commands, motion timings or model outputs would be identical in a new run. It never recomputes competing methods' scores from the literature. The included records are AirDive evaluation outputs and protocol metadata. The bundle excludes model weights, simulators, scene assets, videos, credentials and private launch environments. Upstream models and benchmarks retain their respective terms. The repository license governs AirDive code.

In the full repository run `python3 -m unittest discover -s tests -p 'test_reproduce_paper.py'` to exercise the isolated bundle, damaged data and missing-file checks. The older `reproduce.sh` entry point still serves the earlier release.
