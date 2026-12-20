# Shared opening moves and later decisions

From the extracted archive root use Python 3.9 or newer. All three commands run offline with the standard library.

```sh
python3 -IB decisions/check.py
python3 -IB decisions/check.py --csv figure > figure6.csv
python3 -IB decisions/check.py --csv table > table10.csv
```

## How to read the results

The first two tasks test one wrist camera check (Figure 7). The remaining four test separate changes to manipulation (Table 10). For each task the panel row repeats a failure from the original 54 episodes. Revised uses the same roster entry. The records here cannot establish pixel equality at reset. Additional uses another seed and layout with the revised controller and lacks an original control on that input. These six triples reuse six panel records and introduce twelve development trials. They have no effect on the panel scores or on the planned benchmark. They are separate from the earlier targeted trials and the instrumented mug tests.

In runs.csv, dispatch, change and feedback are seconds since warm session construction. They denote first joint dispatch, first qualifying target change and first qualifying feedback. Extra decimal places preserve the plotted coordinates without implying clock accuracy. The control call duration has a different origin and is rounded to milliseconds. The success flag is the native verdict. Scores may include partial credit. The script checks that the six original references each agree with one distinct panel row at the released precision.

For Figure 7, draw a segment on the same linear time axis from dispatch to feedback for each row. Place a filled circle at dispatch and an open square at feedback. The last row for each task is unpaired. Reported symbols come from the program. A question mark is an unresolved position, which may include the intended blank. Substitutions are left plus right replacements divided by recorded attempts, shown as counts. Empty telemetry fields mean the check was absent. Repeated numbers in reset_query_after_steps denote distinct requests following the same number of completed simulator steps. The check's first request came after step 42, well after the first feedback at step one. In opening.csv the first movements are measured in simulator steps. The six absolute right arm joint displacements at the first response are in radians rounded to twelve decimal places.

## Evidence boundary

The authors checked source digests, native outcomes, control programs, step accounting and original input identities before extracting these summaries. The hashes in the script detect changes to the input CSVs after line ending normalization. They cannot authenticate the source logs. This release omits episode identifiers, seeds, layouts, raw commands, images, camera poses and historical rosters. It cannot independently verify input matching, historical overlap, full first target equality, camera accuracy, physical object contact or the original timing thresholds. A missing historical match does not establish an unseen input. Some rows remain recognizable from published examples.

The panel ran first, the batch limit changed, and failures were selected for diagnosis. Each revision was tested once per input. The release cannot estimate causal effects, regressions on successful inputs or transfer to unseen tasks. The feedback gap is descriptive. The program's reading of a scene is not ground truth.
