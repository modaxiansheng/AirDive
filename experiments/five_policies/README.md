# Corrective schedules for five learned policies

The study asks whether a policy can borrow another policy's choices of when to correct. It compares π0.5, two OpenVLA-OFT checkpoints, X-VLA and SmolVLA on 20 LIBERO-Plus tasks. We use the released weights without updating them.

From the repository root run `bash reproduce_paper.sh` for the [complete paper recount](../REPRODUCE.md). For this study alone run the following commands in this directory.

```sh
python3 -IBS recount.py
python3 -IBS recount.py --all --tsv five.tsv
```

The standard-library script reconstructs the calibration rankings and held-out outcomes from `episodes.csv.gz`. It compares the results with 207 entries in `published.tsv`. A repeated number in two sections gets two checks. The TSV preserves unrounded estimates and interval endpoints. The checks do not use timings, images or packaged model weights.

## What is paired

Each task appears under a changed arm start and a changed object layout. Each of these 40 groups has eight calibration starts and ten separate evaluation starts. At each start every policy runs with no step, Look and Restart. The three branches share environment and policy seeds. The script matches state and scene hashes and checks each episode ID against the pre-run lists in [analysis/lists](analysis/lists).

| Records | Episodes | Role |
|---|---:|---|
| Counted | 10,800 | 720 starts × five policies × three branches. The 400 held-out starts per policy determine the scores. |
| Trial | 720 | 48 development starts × five policies × three branches. Four policies met the criterion. X-VLA solved 42/48 without a step, above the trial range. The [group rule](analysis/RULES.md) retained all five. |
| Repeat | 200 | Forty trial starts per policy, no step, new policy seed. Fifteen outcomes changed. The two remaining blocks of the 600-row plan were never executed. |
| Original LIBERO | 200 | Separate checks in `original_libero.csv`. Three policies have 60 starts each and two have 10 each. |

The trial and repeats contribute no counted starts. The archive provides the initial state, scene, command and recorded weight digests, steps, target coordinates and outcomes. It omits host identifiers and wall-clock timings. Digests support consistency checks on the records. They cannot establish that a new setup will produce identical images or actions.

## Scoring

A calibrated policy ranks groups by rescues minus broken successes, then allocates at most ten places to positive groups. Tied groups share the last places. The analysis averages the 20 directed exchanges. It resamples the 20 tasks 10,000 times with seed 20261229, keeping the two changes together. A positive exchange loss means the receiving policy benefits from choosing its own schedule.

| Held-out successes per 100 requests | Look | Restart |
|---|---:|---:|
| Own schedule over an even spread | 9.4 [6.6, 12.1] | 5.1 [2.3, 8.1] |
| Loss from borrowing | 2.6 [0.7, 4.6] | 2.9 [0.9, 4.8] |
| Loss after excluding X-VLA | 2.0 [0.1, 3.9] | 1.8 [−0.1, 3.8] |

Look clears the view, locates a target using an overhead image and simulator geometry, and moves the gripper above the target. Restart opens the gripper and returns the arm near its initial pose if the episode remains unsolved after 150 Spatial or 190 Object commands. The counted limits are 330 and 420 commands. At the usual 220 and 280 limits, the Restart exchange loss includes zero.

### Same calibration budget

This comparison is exploratory. Each target receives a schedule from the four other policies. Each donor contributes two paired starts in each group. A single borrowed schedule uses eight paired starts. Both consume sixteen calibration executions per group for a given corrective step. For each draw, sum the four donors' calibration increments, rank the groups and allocate places. Average 400 such schedules and score them on the unchanged held-out starts. Resample tasks for the interval after averaging the schedules.

| Pool minus borrowing | Look | Restart |
|---|---:|---:|
| Independent draws per donor | 1.95 [0.72, 3.38] | 1.65 [0.78, 2.58] |
| Disjoint starts across donors | 2.12 [0.86, 3.61] | 1.63 [0.77, 2.56] |

The first comparison draws two different starts from each donor's list of eight. Different donors can receive the same physical start. It uses one seed-1 stream for Look followed by Restart. The second comparison sorts starts by variant ID, shuffles the eight IDs once per group and gives each donor a disjoint pair. It resets seed 5 for each step. The two procedures differ in their coverage of physical starts. Both exclude the target policy.

## Independent checks

- `rng.py` implements the draws used by the standard-library recount. With NumPy installed, `python3 rng.py` checks the task draws and within-group permutations.
- The original study analysis is under [analysis](analysis). Its public loader verifies the frozen list hashes and leaves unpublished timing fields empty. Use an unused output directory for the following optional NumPy cross-check.
- [install.md](install.md) describes the release adapters and prerequisites for new simulation. These adapters are separate from both offline paths.

```sh
python3 -IBS recount.py --split check
python3 -B analysis/gate.py analysis/lists/trial.csv check/trial.csv check/gate.json
python3 -B analysis/analysis.py analysis/lists/counted.csv check/counted.csv check/results \
  --trial analysis/lists/trial.csv check/trial.csv --rerun check/rerun.csv --gate check/gate.json
```

To regenerate the four lists from a separate LIBERO-Plus installation, set `LIBERO_PLUS_TASKS` to the absolute path of `libero/libero/benchmark/task_classification.json`. The generator verifies the source digest before drawing. The tests use NumPy and pytest. The regeneration tests skip when the upstream file is unavailable.

```sh
python3 -IBS analysis/make_list.py check/lists "$LIBERO_PLUS_TASKS"
diff -ru analysis/lists check/lists
python3 -B -m pytest -q analysis/test_analysis.py analysis/test_make_list.py
```

The archive reflects direct rounding from the underlying estimates. In particular, resampling calibration as well gives a Look upper endpoint of 5.047203125, displayed as 5.0. Filling X-VLA's empty places gives a Restart source-loss upper endpoint of 11.4460402983, displayed as 11.4. The equal-budget comparison retains two decimal places to avoid ambiguity near the one-decimal boundary.
