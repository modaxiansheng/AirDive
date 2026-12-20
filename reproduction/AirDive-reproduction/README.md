# AirDive | Reproducing the development analysis

Use Python 3.9 or newer. All calculations use the standard library and run offline. No model files, simulator or accelerator are required. From the extracted directory, run

```sh
python3 -I -B reproduce.py > summary.json
python3 -I -B reproduce.py --csv curves > curves.csv
python3 -I -B reproduce.py --csv bars > bars.csv
python3 -I -B reproduce.py --csv timeline > timeline.csv
```

Every command verifies all input tables before emitting output. Omitting redirection displays the result. SHA-256 digests detect changes to the released tables after normalizing line endings. They cannot authenticate the underlying experiments.

## Populations and provenance

The panel contains 54 completed RoboDojo development episodes from one frozen controller, one input per configuration. The authors checked original file digests, input identities, controller versions, action accounting and simulator verdicts before extracting these measurements. The release removes identifiers, host details, prompts, images and program code. Some rows can still be linked to examples in the paper.

The targeted study revisits six failures already in the panel and adds twelve runs with revised programs. Only six revised runs have original-program controls with the same seed and layout. The other six use additional inputs. The script never appends these trials to the 54-row panel. None of the development observations counts toward the planned 6,300-episode evaluation.

## Panel analysis

- **Events.** In `episodes.csv`, D is first dispatch, C is the first qualifying target change and F is the first matching feedback. Times in seconds start at warm session construction and are rounded to microseconds. C and F can refer to different steps. At F both command and observation differ from their own reset references on the same coordinate by at least 0.001 radians for an arm joint or 0.01 of normalized gripper aperture. The signal class describes the recorded side. A blank denotes absence. The response step counts simulator actions from one. The reset and control durations are in seconds rounded to milliseconds. The control call includes program loading and has a different time origin.
- **Denominators.** Each finite deadline uses strict inequality. Missing feedback misses the deadline. Medians and P95 use finite observations only. P95 interpolates at zero-based position `0.95 * (m - 1)` among m ordered measurements. All 54 dispatches give a P95 of 2.326 s. On the same 53 episodes with both events, the dispatch and feedback P95 values are 2.333 and 5.893 s.
- **Coverage and completion.** Success is the eventual binary simulator verdict. At five seconds 48 episodes had feedback, 28 of these succeeded, and 20 failed. The 6 late or absent responses include 3 successes. The optional curves.csv and bars.csv give additional deadline sensitivity and group counts. For Figure 2 use response.py in the parent directory. The figure uses linear time and includes the target change curve.
- **Weighting and sensitivity.** The macro rate weights each of the five dimensions equally. Generalization has two equally represented configurations per task. Other dimensions have one. The pooled rate weights each row equally. The initial 40 observations are nested in the 54. The other 14 are labeled additional in this panel. For the time decomposition, cap each time at five seconds before subtracting times from the same row. Check the resulting means by integrating the differences between coverage curves in linear seconds. Time shares are ratios of means. Leave-one-out ranges describe sensitivity to composition.
- **Perception.** Rows of `perception.csv` match the order of `episodes.csv`. Counts come from three different interfaces. A mask hit, a reused encoding and a geometry hit are not interchangeable and cannot establish a latency reduction.

## Targeted diagnostics and traces

- **Repair comparisons.** In `revisions.csv`, original and revised share an input. Additional is a separate run of the revised program. The six original rows are checked against the panel by their extracted events and outcomes. Partial score and binary success are separate. The timeline CSV covers randomized mug hanging on the original input after revision. The target changed before the five-second deadline and feedback arrived after it. The system diagram itself is conceptual.
- **Size sorting.** Plot the original and revised measured columns in `aperture.csv` against simulator step, starting at reset. Each trace stops at its own last step. Values are normalized left gripper openings rounded to eight decimals. A value of one is fully open. Target columns are commanded openings. Only columns labeled right refer to the right gripper. The first left target difference occurs at step 47. The earlier motion request differences in `motion_difference.csv` are Euclidean distances in millimeters between the paired Cartesian goals before that inspection. They show why step 47 is specific to the gripper command.
- **Inspection.** The randomized pair has eight original and one revised left wrist segmentation queries after step 46 in `inspection.csv`. A detection can be rejected by the controller. An empty confidence denotes no detection. `sides.csv` lists absolute left arm joint displacements in radians at the first feedback step for each matched sorting pair, rounded to twelve decimal places. Equality was also checked before rounding. The archive does not establish a causal effect of the wrist pose estimate.
- **Mallet tracking.** For the failed xylophone episode, plot the two pixel columns in `mallet.csv` against key order. The image spans columns 0 through 639. The measured radius is in pixels. Each downward end step marks the end of the requested movement. `closure.csv` gives the measured left opening by step. Full closure after the sixth downward movement cannot prove loss of the mallet or physical contact.

These tables support analysis of extracted events. They cannot reconstruct full sensor streams, validate different feedback thresholds, reproduce camera-pose estimation or independently verify prior exposure. Selected failures do not measure regressions on original successes. Repeated inputs, unmatched additional cases and differences in run order preclude general claims of superiority or transfer.
