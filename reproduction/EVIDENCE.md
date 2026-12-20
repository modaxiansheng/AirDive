# AirDive | Reproducing the response study

This archive accompanies *When Does a Robot Start Moving? Measuring Response and Task Success with AirDive*. Run the commands below from the extracted root with Python 3.9 or newer. All checks use the standard library and run offline.

```sh
python3 -IBS check.py
python3 -IBS check.py --csv labels
python3 -IBS check.py --csv zoom > zoom.csv
python3 -IBS check.py --csv traces > traces.csv
python3 -IBS check.py --csv table1
python3 -IBS check.py --csv table2
python3 -IBS check.py --csv table3
```

To compare with the exact 17-page manuscript, place the matching main TeX file in this directory and run the optional command below. It reads the TeX as text. It checks Figure 8 and Table 11 as well as Figure 1 cell by cell and point by point, Figure 2 curves, areas and counts, Tables 1 to 3, selected numerical claims, Figure 7 readings and a digest of the entire source after normalizing line endings. Later revisions will fail the source check even if their numerical content agrees. The default commands require no TeX file.

```sh
python3 -IBS check.py --tex AirDive_ICML2027.tex
```

## Check observed times and early outcomes

Check Table 1 and paired outcomes with the following command. See deadline/README.md for counting rules.

    python3 -IBS deadline/check.py --tex AirDive_ICML2027.tex

## Check full-evaluation denominators and public comparisons

Protocol files include only the sampling plan and published comparisons. See protocol/README.md for the weighting and the scope of the audit.

    python3 -IBS protocol/check.py --tex AirDive_ICML2027.tex

## Check program assignments and Figure 3b

Run the following check on the anonymous routes and episode counters from run P.

    python3 -IBS method/check.py --tex AirDive_ICML2027.tex

See method/README.md for the scope of the input comparison, the program groups and the counting conventions. Each episode in the matrix contributes once.

## Check the complete parallel development run

This revision adds one complete development panel P. The 54 observations in parallel/results.csv were collected independently of the 54 times in B. Their input assignments are the same ones used to regroup B in Figure 4. Run the separate check for Table 13 and Figure 9 with the following command.

    python3 -IBS parallel/check.py --tex AirDive_ICML2027.tex

The results describe repeated development inputs, with zero credit toward the full evaluation. See parallel/README.md for timing boundaries and the controller changes.

## Check the retrospective allocation analysis

Figure 4 and Table 12 use existing revision B records only. The new allocation directory assigns each anonymized row to one of two groups using a later schedule. The root script verifies all points in the plot, the group summaries and interpolation ranks when matching the manuscript.

    python3 -IBS allocation/check.py --tex AirDive_ICML2027.tex

See allocation/README.md for the distinction between a retrospective control and measurements on different machines.

## Audit historical input reuse

The root check now includes history/check.py. This verifies the arithmetic of Section 5.1 and Appendices C and E using three grouped tables. An exact match takes priority over a match at the same configuration and index under another seed. Missing evidence cannot establish that an input was unseen. A new run would require new outcomes for all 6,300 entries. See history/README.md for the inventory definitions and evidence limits.

    python3 -IBS history/check.py --tex AirDive_ICML2027.tex

## Check the retest timeline and native outcome

The revised Figure 3c and the calculation in Appendix F use a separate development retest. See timeline/README.md for the clock, data fields and limitations.

    python3 -IBS timeline/check.py --tex AirDive_ICML2027.tex

## Check clock boundaries and Figure 3c

The root check includes clocks/check.py. Use the command below to inspect the two timing intervals separately, verify late and missing events, distinguish gripper-only responses from arm responses and check the timeline in Figure 3c. The illustrated mug retest is outside both main comparisons. See clocks/README.md for the fields and limitations. This archive covers the main manuscript only.

    python3 -IBS clocks/check.py --tex AirDive_ICML2027.tex

## Start with the two complete development runs

A denotes the original development run. B denotes a later revision on the same 54 roster entries. The new comparison directory contains the matched extract behind Table 2, Figure 8 and Table 11. The full check validates the crosswalk to A. See comparison/README.md for computation and limits.

```sh
python3 -IBS comparison/check.py --csv dimensions
python3 -IBS comparison/check.py --csv transitions
python3 -IBS comparison/check.py --csv timeline
```

The Table 1 CSV includes all three runs, with Pass and Fail counts within Early. Tables 2 and 3 export A, including the left-hand counts of Table 2. The comparison export gives both sides. Figures 1, 3, 6 and 7 include separate targeted observations. Their labels for revised programs refer to individual retests. Those observations are excluded from B. The fourteen reset audit runs are also separate. The original time decomposition, task examples and sensitivity analyses below describe A.

## Reading Figure 1

The run pair uses a selected failed example of randomized size sorting and one retest. The revision failed on another input. Each program's first qualifying feedback was in its left arm on step one. Times of 0.904 and 0.877 seconds start at warm session construction. The gripper values in the next two columns refer to a later simulator step.

- Compare the two left gripper target columns on shared steps. They first differ at step 47, with targets 0.85 and 1.00. The measured openings are 0.92603141 and 0.99846959, which display as 0.926 and 0.998. One means fully open. The marker locates the first target difference. Measured values can differ earlier.
- Plot the measured column against simulator step for each program. The zoom spans steps 40 through 60 inclusive. Each of the two complete traces includes reset and ends at its own terminal step, 973 or 652. The zoom reuses 42 observations from the 1,627 displayed in the complete traces.
- The six absolute joint displacements on the recorded side agree at step one. However, the fifth and sixth Cartesian requests already differ by 0.316228 mm. The script computes these distances from differences along three axes and checks them against the released distances.
- The controllers queried wrist localization after step 32. The segmentation comparison in the text concerns the later inspection after step 46. The original returned six detections across eight queries and accepted no mask. The revision accepted a detection after one query. Both first detections had confidence 0.95703125. Controller acceptance is an extracted decision, not something that follows from the confidence alone.

## Reconstructing Figure 2

Run `python3 -IBS response.py` in the extracted directory with Python 3.9 or newer. This script reads only the anonymous development panel in `AirDive-reproduction/episodes.csv`. The optional `--tex AirDive_ICML2027.tex` reads the accompanying manuscript as plain text. Use `--csv steps` for the vertices of each step curve and `--csv outcomes` for the cells of the outcome display.

### Time in the five-second window

All three clocks start at warm session construction. For each of the 54 episodes the entries D, C and F are first command dispatch, first qualifying target change, and first qualifying feedback. The last event requires command and measured movement on the same coordinate relative to their respective reset references. The first target change can occur on an earlier step. The panel records the accepted event times and omits raw joint trajectories. A blank denotes an unobserved event.

- Panel (a) uses a linear axis from zero to five seconds. Each curve counts episodes with an event strictly before each time. The two vertices per event delimit its jump. The horizontal line up to the jump gives the count at the boundary. The clock is in microseconds in the exported CSV.
- Stop the clock at five seconds from session start. Replace each later or absent time with five seconds and subtract the adjacent clipped times within each episode. For the independent calculation, ignore episode identity and integrate the gaps between the three count curves over the same five seconds. The script checks exact agreement using the six decimal places in the released times. The areas sum to 36,109,455 microseconds before target change and 13,303,348 microseconds after target change. Divide each by 54 to obtain the displayed means. The first area divided by the sum of both areas is 73.1%. This is a ratio of sums. It includes all six episodes with late or absent feedback.
- The areas describe elapsed time. They do not establish which operations caused a delay or how much time a different controller could save. The underlying times have been rounded for release. The integer agreement tests the arithmetic on those entries.

### First feedback and eventual success

Each marker in panel (b) represents an episode. Circles show successes and squares show failures. Feedback before five seconds, feedback at or after five seconds, and no qualifying feedback are distinct categories. Use the final native binary verdict regardless of completion time. The single episode with no qualifying feedback remains in the denominator. The script checks the counts for all displayed groups, the total marks in each cell, the two step-curve intervals, their polygons and the areas in Appendix A. The full numerical package also checks the source digest.

### Boundaries of verification

The panel includes one development episode per configuration, with prior exposure described in the manuscript. It does not supply a full benchmark result, a speed comparison, or a test of generalization to unseen tasks. The extract does not contain identifiers, seeds, programs, sensor traces or simulator state. It supports recomputation from previously accepted event times. Authenticating the original execution or changing the threshold retrospectively would require additional evidence.

## Reading the original results

The 54 development inputs include one per configuration. A target and its measured coordinate must both depart from their own reset references. The deadline is strictly before five seconds. One episode had no qualifying feedback. It stays in deadline and success denominators. Table 1 uses 54 dispatches for dispatch P95 (2.326 seconds). Restricting both events to the 53 entries with feedback gives 2.333 and 5.893 seconds. The revised abstract compares feedback P95 in A with feedback P95 in B using each run’s observed sample. In Table 2, Both requires timely feedback and eventual native success. It imposes no deadline on completion.

The new context.json contains selected program summaries. A prefix lists simulator actions charged to each high-level gripper call before first feedback, or throughout the trial if feedback was absent. In the failed image-guided conveyor trial, 60 calls advanced 120 steps without a response. In the returning-object trial, 96 calls advanced 192 steps before feedback at step 193. The two mug runs made 25 and 26 localization queries before response. The imitation program deferred 15 reset-frame prompts on each of three views. A dispatch time links each of these seven examples to a unique released row within this archive only.

## Other figures and studies

The root script runs the existing numerical analyses and a separate audit of initial images. See each directory's README for details.

- AirDive-reproduction covers timing, capability averages, sensitivity, observation reuse and the first six paired revisions. Use response.py for Figure 2. Use AirDive-reproduction/reproduce.py with `--csv timeline` for the data behind Figure 3. The control diagram is schematic. The same directory contains the mallet observations for Figure 5.
- wrist covers the four instrumented mug trials in Figure 6 and Table 9.
- decisions covers Figure 7 and Table 10. Four revised digit and equation trials activated a separate camera check. For the two additional inputs there are no original controls on those inputs. The six rows in decision_rows contain task, condition, dispatch time, feedback time, displayed feedback time, replacement count over checks, program reading and verdict. A question mark is unresolved and may include the intended blank. Run `python3 -IBS decisions/check.py --csv figure` for headers. All follow-ups remain outside the original panel.

- reset covers Table 7. The five groups include 14 separate runs. All nine comparisons with a designated reference differ in their initial RGB images. These nine are included in the fifteen comparisons across all pairs. No performance or selection data from this audit are included. Run `python3 -IBS reset/check.py` for this table alone. The manuscript check also tests its displayed counts, nodes and edges.

## Limits of the evidence

The authors checked source records before extracting these values. Digests test consistency of the distributed files. They cannot authenticate an experiment. The package omits input identifiers, full commands, images, masks, simulator state, source logs, programs and historical rosters. It cannot independently confirm matching, prior exposure, threshold crossings on other coordinates, the mask acceptance rule, physical contact or the correctness of a camera pose. Confidence, rejection and acceptance refer to recorded outputs. The public values do not reproduce the experiment, the full geometric reconstruction, external baseline claims or the planned 6,300-episode benchmark. Some examples can be recognized from the manuscript. The selected pairs cannot establish causality, transfer or speedups.
