# LIBERO Goal timing extensions

The timing gain repeated on different starts for the original three tasks. The other three tasks already met the 100 ms target in both conditions. In those runs, both versions sent the same commands for every pair.

|Development panel|First motion P95 (ms)|Task progress P95 (ms)|Moved by 100 ms and solved|Solved|Rankings used|
|---|---:|---:|---:|---:|---:|
|Different initial states|167.36 → 75.00|167.37 → 75.01|5 → 15|15 → 15|5 → 0|
|Different tasks|72.18 → 71.70|72.19 → 71.71|15 → 15|15 → 15|0 → 0|

Each cell compares waiting with the combined policy across 15 starts. Every trial registered motion and task progress. In the first panel, all ten additional timely successes came from Goals 3 and 5, five each. In the second panel neither policy used a ranking or a cached preview. A difference of 0.48 ms on these 15 starts provides little evidence of a broader speedup.

The 20 Hz setting caps command frequency. In the raw simulator logs we observed ten intervals above 100 ms in the first panel, all between clearing the plate and tracing its rim. The longest interval was 273.59 ms. The model had already replied in each case. The second panel had no intervals above 100 ms. These interval measurements come from the step logs and cannot be recomputed from the per-episode CSV.

Run the checks from the project root with Python 3.10 or newer. Only the standard library is needed.

~~~sh
python scripts/verify_frame_extensions.py
python scripts/verify_frame_extensions.py --json
python tests/test_frame_extensions.py
~~~

The CSV holds two development panels from the existing Base roster, with 15 starts per panel and two runs per start. Each panel alternates AB and BA, beginning with AB. The earlier timing panel used Goal tasks 0, 3 and 5 at episodes 8 through 12. The three panels have disjoint task and episode combinations. Report each panel separately. They do not establish generalization to unseen tasks.

|Panel|Zero-based Goal tasks|Zero-based episodes|Change from the earlier timing panel|
|---|---|---|---|
|starts|0, 3, 5|13 through 17|Different initial states|
|tasks|1, 2, 4|8 through 12|Different tasks|

Both arms use the same online Qwen3.5-4B ranker, 20 Hz pacing, seed 2026, and 300 native steps. A waits if ranking is needed. B can reuse same-frame geometry and takes the ranking only when ready at dispatch. Each run sends one model request. Ranked counts replies used for dispatch. Gate pending records a failed readiness check. Some decisions bypass ranking. Preview consumed counts reuse events. This comparison changes two mechanisms together.

## Reading the results

- Cold marks the first episode after model startup in each panel. Its partner is warm. The warm group keeps only pairs where both episodes were warm. One-time model loading is outside episode clocks.
- First motion is at least 1 mm from the initial tool position. Task progress is at least 1 mm closer to the current target from the start of its segment. Task commands and progress exclude holds and view clearing. Times start at policy entry. Full episode duration includes reset and is in seconds. Model and request times are durations. Ready and decision times are elapsed from policy entry.
- A blank event means it was unobserved. No command means no non-hold action. No motion means the tool never reached the displacement threshold, including runs with no steps. Failed episodes and missing events stay in the denominator for success within 100 ms. This intersection requires the event by 100 ms inclusive and eventual native success. It does not require completion by the deadline.
- For each clock, both arms must have an observed value for that pair to enter the timing distribution. The JSON includes the matched count, percentiles, and paired B minus A differences. P95 linearly interpolates at zero-based position 0.95 times (n - 1), using the full precision of the exported timing values. The small-panel tail is descriptive.
- Input and trace hashes fingerprint separate groups of upstream SHA-256 fields using compact sorted JSON. Input combines the input, instruction, normalized instruction, settled state and vision hashes. Trace combines command record, feedback, trajectory and native action hashes. Other hashes identify separate command, first task, first target, feedback, waypoint program, model score and request records. Comparisons that remove holds preserve the original clocks.

The verifier checks the registered roster, order, evidence fingerprints, counts, clocks and estimates. The CSV omits simulator logs and images, so physical events cannot be independently reconstructed from it.
