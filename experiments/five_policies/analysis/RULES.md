# Learned-policy study 2: rules, to be sealed before the first counted episode

Written 2026-12-26, before any trial or counted episode of this study. The specification is ../SPEC.md; sections 1 to 7 write its decisions as rules. Every choice that SPEC.md leaves open is marked **[added]**. Seal together: this file, lists/*.csv, make_list.py, analysis.py, gate.py, the code of simulator, steps and policies, and the hashes of the weights.
Known when this was written: all results of the last study (27 LIBERO-PRO tasks; Pi0.5 and OpenVLA-OFT-R are the same weights as here). Its times of success set the restart times. After the trial, its 720 outcomes are known too; both facts are disclosed.

## 1. Size
| part | episodes |
|---|---:|
| wiring checks, development starts only | at most 480 |
| trial: 48 development starts x 5 policies x 3 branches | 720 |
| counted: 40 groups x 18 starts x 5 policies x 3 branches | 10,800 |
| all together | at most 12,000 |

Each trial and counted episode counts once. A program fault (not a failure of the policy) is repeated once with the same seeds; a second fault gives an episode without a result **[added, as in the last study]**.
**[added]** An attempt that is cut from outside (process killed, policy server or card lost) is no program fault: its outcome was never seen, and it is run again with the same seeds. After 6 attempts of any kind the episode has no result. The queue stops by itself after more than 10 program faults or 5 lost policy servers since its start; it is not started again before the cause is known, and the cause is reported.
**[added]** Repeats of trial starts (rerun.csv) come out of what the wiring checks leave of the 480. They run after the counted episodes, only in whole blocks of 200 (40 starts, one per group, x 5 policies, one branch), in the order none, look, restart. If fewer than 200 are left, there are none. Every attempt counts towards the 12,000, also one that was cut or had a fault; the queue refuses to pass it.

## 2. Groups and starts
- 40 groups: libero_spatial and libero_object, tasks 0 to 9, categories "Robot Initial States" and "Objects Layout". A start is one official LIBERO-Plus variant with official init state 0.
- Source: task_classification.json, sha256 faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6.
- One generator, Python random.Random(20261228). **[added]** Groups in the order suite, task, category (robot, layout), variants sorted by official id; per group 20 drawn without replacement: 2 development, 8 calibration, 10 held out, in the order drawn.
- **[added]** Trial: the first development start of each group, plus the second one of 8 groups, 2 per suite and category, drawn next from the same generator.
- **[added]** Seeds: the environment seed is the official id of the variant; the policy seed is the crc32 of suite letter, task, category letter, id and repeat number. All branches and all policies of a start share both. A repeat has the same environment seed and another policy seed.
- Instruction: the command of the original task (file name without the suffix of the variant), for every policy and branch.
- Limits: 330 commands (spatial), 420 (object); every command counts, also those of a step. Usual limits for the secondary result: 220 and 280.
- **[added]** Task numbers follow the original LIBERO order; checked against the numbers LIBERO-Plus gives its robot starts.

## 3. Branches
none, look, restart, exactly as sealed in the code. Restart after command 150 (spatial) or 190 (object) if the episode is not solved. Times and motions are fixed before the first trial episode.
**[added]** The look keeps the target rule of the last study without a change. It is known from development starts that it takes the orange juice for the milk (4 of 4 starts; 2 of the 40 groups). The groups stay, the rule is the same for all policies, and this is disclosed.
**[added]** Commands that the policy had planned beyond the restart time are thrown away. After a restart the policy keeps no memory of the episode and goes on with fresh random numbers (its call number goes on); after a look it starts with the same random numbers as in the branch none. **[added]** Up to the restart time the branch restart replays the recorded commands of the start's own run without a step, so both branches are the same run until then. Reason: the card's pictures of one state are not exactly repeatable (differences of 1 of 255 in a few values, spatial suite only), and in the wiring check the policy drifted apart before the restart. The replay must reach the same hand poses, otherwise it counts as a program fault. If the run without a step has no result, the policy itself runs from the start. For the look the same noise cannot be removed; it adds to its rescued and broken counts and is disclosed. The seconds of the replayed policy calls are added to the seconds of the episode.
If a step itself solves the task (for example the opened gripper drops the object at its goal), that is a success of its branch.

## 4. Schedule (per step, per policy)
- Net count of a group = rescued minus broken on its 8 calibration starts, step against no step.
- Budget: 10 of 40 groups. Highest net count first. Groups with net <= 0 get nothing; places stay empty.
- Groups tied across the last place share the places left equally: each gets the same fraction of its expected gain.
- **[added]** A place is charged for the whole group, also for starts that a restart does not touch because they are solved before it. The share of starts in which the step really ran is reported.

## 5. Primary measures (held-out starts only, per 100 requests), for look and restart separately
- g(b,t) = success with the step minus success without it, mean of the 10 held-out starts of group t, policy b.
- V = mean over the 5 policies of sum over t of g(b,t) (S(b,t) - 10/40) / 40. The even spread uses the full budget even if the own schedule does not.
- L = mean over the 20 ordered pairs of sum over t of g(b,t) (S(b,t) - S(a,t)) / 40.
- Interval: the 20 tasks are drawn with replacement, both categories of a task together, 10,000 draws, numpy default_rng(20261229), percentiles 2.5 and 97.5 (95 %) and 1.25 and 98.75 (97.5 %). Schedules stay fixed.
- An episode without a result counts as a failure and is listed. The analysis computes nothing while an episode of the list has no row.
- **[added]** All 5 policies stay in V and L, also those that did not meet the gate.

## 6. Verdict
Per step, first row that fits, 95 % intervals:

| result | verdict |
|---|---|
| V low <= 0 | no value; transfer is untested |
| V low > 0 and L low > 0 | holds: schedules of learned policies cannot be exchanged freely |
| V low > 0 and L high < 2 | schedules transfer |
| anything else | undecided; no starts are added |

- Both steps "holds" with 95 % intervals: "holds for both steps".
- One step only: it needs V low > 0 and L low > 0 with the 97.5 % intervals. **[added]** If it passes only with 95 %, its verdict becomes "undecided".
- **[added]** If L low > 0 and L high < 2, the verdict is "holds", with the words "the loss is below 2".
- **[added]** "transfer" and "no value" use 95 % intervals per step, with no correction for two steps.

## 7. Gate after the trial
A policy meets it with a success without a step from 20 % to 85 % of the 48 starts (10 to 40 successes) and at least one step that rescues at least 5 starts. **[added]** Rescued means failed without and solved with the step; broken starts are not subtracted, but reported. At least 3 of 5 policies must meet it. Otherwise the study stops; no other tasks or steps are tried. **[added]** An episode without a result counts as a failure here too.
Speed and memory of the trial set the number of workers, nothing else.

## 8. Planned secondary results, no verdict
Written "V, L" when both are reported with their interval.
1. Each policy's V, each ordered pair's L, mean L per target policy and **[added]** per source policy.
2. L without the pair of the last study (18 pairs), and between different makers of the weights. **[added]** These are the same 18 pairs, because Pi0.5 and OpenVLA-OFT-R are the only two from one maker. Therefore also: different makers and different kinds of model (16 pairs, without OpenVLA-OFT-R with OpenVLA-OFT-S), and the pair of the last study alone.
3. Each category: V, L with the schedules of section 4 on its 20 groups; **[added]** and with schedules made inside the category, 5 of 20 groups.
4. Budgets 2, 5, 10, 15, 20 groups and no cap. **[added]** Without a cap every group with net > 0 gets the step, and the even spread uses as many places as the own schedule.
5. Groups ranked by the policy's own failures without a step on the calibration starts (no use of gains; groups without a failure get nothing): V, L and the loss against the ranking by gain.
6. One common schedule from the summed net counts of the 5 policies: V and loss against the own schedule. **[added]** Also from the other 4 policies only.
7. Same policy, other calibration starts: 2,000 times the 8 calibration starts of a group are drawn with replacement, the schedule is made again, and the loss against the own schedule is computed (mean over policies; mean and 95 % range over the draws; share of draws with at least L). **[added]** L minus the mean of this loss, with the interval of section 5. A resampled schedule is noisier than one from fresh starts, so this comparison is hard on L, not easy.
8. Predicted against held-out loss over the 20 pairs: the paper's worst-case formula on the calibration counts, and **[added]** the calibration loss of the schedules used. Rank correlation, exploratory: the pairs share policies and starts.
9. Schedule learned in one category, used in the other category of the same tasks (5 of 20 groups): its V, and its loss against the schedule of the category itself.
10. Success at the usual limits: counts, and V, L with success only up to 220 or 280 commands and schedules made again. The policies ran with the longer limit; only the count is cut.
11. Commands and seconds per episode and branch, commands of the step itself, share of the limit, share of starts in which it ran.
12. Look: target right (within 3 cm in x and y), more than 3 cm off, no target, no record; success in each case.
13. Repeats of trial starts, if there are any. **[added]** Without extra episodes: starts solved before the restart time must be solved at the same command in the branches none and restart; the number that are not is reported (0 is expected because of the replay).
14. **[added]** Always minus never, rescued and broken per policy; places decided by ties and the best and worst V and L over whole-group choices among the tied; borrowed schedule minus even spread.
15. **[added]** Sensitivity: even spread with the places really used; the 40 groups resampled one by one; each suite; starts with an episode without a result removed in both branches; only the policies that met the gate; an interval that also resamples the calibration starts (2,000 draws; resampled schedules are noisier, so its centre lies lower than the estimate).

## 9. Limits to state with the result
- The interval treats the schedules as fixed. It does not contain the draw of the calibration starts (item 15 does).
- With 20 tasks a percentile interval is a little too narrow: in simulated studies with no true loss, L low > 0 came out in 3 to 6 % instead of 2.5 % (POWER.md).
- X-VLA and SmolVLA see pictures of 256 x 256; LeRobot's published commands render 360 x 360. All policies settle for 10 commands (RLinf uses 15) and have 330 or 420 commands (X-VLA is published with 800). SmolVLA runs the published revision that executes 10 actions per call, not 50.
- 20 tasks from two suites, 5 policies, one simulator. The two categories of a task are not independent, and the 20 pairs come from 5 policies.
- A policy near 0 % or 100 % in every group adds about 0 to V and L and makes both smaller.
- L also counts sources whose own schedule is mostly noise, for example a policy that solves almost everything. A loss from such a source shows a useless schedule, not a different need. L per source and each policy's V must be read together.
- Small values: L depends on how much groups differ. If V is small, a small L says little about transfer.

## 10. Not allowed after the seal
Changing rules, code, lists, weights or times; adding starts; other tasks or steps; another verdict; filling counted results with trial, development or repeated episodes; stopping or going on because of partial results. Nobody reads outcomes before the last counted episode has a row; progress reports show numbers of episodes only.
