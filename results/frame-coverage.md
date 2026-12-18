# LIBERO Goal 6-9 development timing

[Paired episodes](frame-coverage.csv) | [Verifier](../scripts/verify_frame_coverage.py) | [Checks](../tests/test_frame_coverage.py)

The 20 pairs cover tasks 6 through 9 and episodes 8 through 12 in the existing Base roster. Task order rotates by one with each new episode index. AB and BA alternate, ten pairs each. Both runs use seed 2026, a 300-step budget including holds, and a 20 Hz command rate limit. The first A episode is cold. The warm stratum contains only pairs in which both runs were warm.

A waits if dispatch requires a ranking. B reuses eligible geometry from the same frame and takes the ranking only if ready at the dispatch check. Both arms send an online Qwen3.5-4B request per episode. A completed response can go unused. Timing fluctuations on identical commands alone cannot establish an effect of either mechanism.

|Stratum|Pairs|Success A / B|Motion by 100 ms and success A / B|Motion P95, ms A / B|Timed pairs|Rankings used A / B|Identical commands|
|---|---:|---:|---:|---:|---:|---:|---:|
|all|20|18 / 18|18 / 18|70.82 / 68.71|20|0 / 0|20|
|Goal 6|5|5 / 5|5 / 5|76.89 / 71.58|5|0 / 0|5|
|Goal 7|5|5 / 5|5 / 5|38.31 / 36.36|5|0 / 0|5|
|Goal 8|5|3 / 3|3 / 3|48.38 / 46.78|5|0 / 0|5|
|Goal 9|5|5 / 5|5 / 5|50.15 / 49.65|5|0 / 0|5|
|AB|10|9 / 9|9 / 9|73.18 / 70.62|10|0 / 0|10|
|BA|10|9 / 9|9 / 9|68.41 / 68.41|10|0 / 0|10|
|warm|19|17 / 17|17 / 17|67.05 / 68.46|19|0 / 0|19|

First motion measures 1 mm of displacement from the initial position. Task progress measures at least 1 mm of approach to the current target from the segment start, excluding holds and view clearing. Both use policy entry as time zero. Full episode seconds include reset. Initial model loading is separate.

Unobserved events are blank. The deadline count includes an episode only when the event occurred by 100 ms and the episode eventually succeeded. All starts remain in that denominator. Paired timing distributions use only starts with observations on both sides. P95 uses linear interpolation at zero-based position 0.95 times (n - 1). The CSV includes fingerprints for input, commands, feedback, and score vectors. The verifier can check agreement and recompute summaries without access to the simulator.

~~~sh
python scripts/verify_frame_coverage.py --json
python tests/test_frame_coverage.py
python scripts/verify_frame_coverage.py --coverage
~~~

The optional coverage check uses task and episode identifiers from [Goal 0, 3, 5](frame-combined.csv) and the tasks subset of [Goal 1, 2, 4](frame-extensions.csv). Together with this panel they cover 50 distinct task and episode combinations across ten tasks. The check excludes the separate episodes 13 through 17 and keeps the timing distributions separate. All three panels are development samples.
