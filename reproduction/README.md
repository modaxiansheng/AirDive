# AirDive offline reproduction · revision 328

Check how often the robot produced measurable feedback before five seconds, how often it completed the task, and how often both happened in the same episode. The records cover **three development runs on the same 54 inputs**. Each input represents one configuration.

## Run the checks

Use Python 3.9 or later with the standard library. No package installation, network, TeX engine, simulator or GPU is required. From the repository root, print Table 1 and verify the accompanying manuscript in one command.

```sh
python3 -IBS reproduction/check.py --tex reproduction/AirDive_ICML2027.tex --csv table1
```

For the full JSON report, the paired outcomes, or the Figure 3c timeline, run the corresponding command below.

```sh
python3 -IBS reproduction/check.py --tex reproduction/AirDive_ICML2027.tex
python3 -IBS reproduction/comparison/check.py --csv transitions
python3 -IBS reproduction/timeline/check.py --tex reproduction/AirDive_ICML2027.tex
```

If you copied just this directory, open it and run `python3 -IBS check.py --tex AirDive_ICML2027.tex`. On Windows, you can use `py -3` in place of `python3`. The checker uses the same Python interpreter to run its local helpers. It reads the TeX file as text and writes results to standard output.

A successful run exits with code 0. The full JSON report includes a `source` field listing the manuscript checks. A changed input or mismatched manuscript raises an error. For a data-only check, omit `--tex` and its filename. Keep the bundled manuscript unchanged when comparing a later draft.

## Expected development results

| Run | Observed feedback | Median (s) | P95 (s) | Feedback < 5 s | Eventual success | Both | Early feedback, failed task |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · original | 53/54 | 1.617 | 5.893 | 48/54 | 31/54 | 28/54 | 20/54 |
| B · revised | 54/54 | 1.537 | 4.228 | 52/54 | 32/54 | 30/54 | 22/54 |
| P · parallel | 54/54 | 1.551 | 4.286 | 52/54 | 35/54 | 33/54 | 19/54 |

All counts use the 54 inputs in each run. For example, P had 52 early responses. Of those, 33 tasks succeeded and 19 failed. Both remaining tasks succeeded after late feedback. In the Table 1 CSV, `early_pass` counts episodes meeting **both** criteria. To recover all eventual successes, sum `pass` across `early`, `late` and `absent` under `deadline.feedback` in the JSON report.

- **Feedback** requires both the commanded target and the measured value on the same coordinate to cross their respective displacement thresholds on the same step. The timer starts at warm session construction. Dispatch, target change and feedback are separate events.
- **Early** means strictly less than 5,000,000 microseconds. Run A has one episode with no qualifying feedback. It contributes to the denominator and misses the deadline. **Success** uses the simulator's final binary verdict, with no five-second completion requirement.
- **Median and P95** use only observed times in each run. P95 interpolates sorted times at zero-based position `0.95 × (n − 1)`. On the 53 inputs with feedback in both A and B, B's P95 is 4.259 s. The 4.228 s in the table uses all 54 observed B times.
- **Counts are pooled.** The separate dimension-weighted summaries give the five capabilities equal weight. The pooled counts above describe the development roster only.

## Trace the numbers

| Question | Evidence | Report key |
| --- | --- | --- |
| How do A and B compare on matched inputs? | [Matched episodes](comparison/matched.csv) and [matching rules](comparison/README.md) | `two_panels` |
| How does P compare on the same inputs? | [P records](parallel/results.csv) and [timing rules](deadline/README.md) | `parallel`, `deadline` |
| Where did time elapse in A? | [Events in seconds](AirDive-reproduction/episodes.csv) and [clock audit](clocks/README.md) | `figure2`, `clock_audit` |
| What changed in Figure 3c? | [Separate retests](AirDive-reproduction/revisions.csv) and [timeline](timeline/README.md) | `timeline` |
| Which inputs had prior exposure? | [Grouped history](history/README.md) and [evaluation plan](protocol/README.md) | `input_overlap`, `protocol` |

The `row` field in P addresses the zero-based data row in the matched CSV. Its `original_*` fields repeat run A from the earlier episode extract. Count A once. For the five-second window in A, the summed dispatch-to-target interval was 36.109455 s, followed by 13.303348 s from target change to feedback. The first interval accounts for 73.1% of the combined time after clipping late and missing events at five seconds.

Figure 3c follows one separate randomized mug retest. The first command came at 0.511023 s, the first target change at 4.939577 s and the first qualifying feedback at 5.248461 s on step 3. The episode failed after 678 steps. This retest contributes zero rows to A, B or P.

## Scope and provenance

These checks reproduce calculations on anonymized extracts. The verifier checks selected figure coordinates, table entries, numerical statements and the full manuscript digest. It cannot reconstruct raw sensor trajectories, authenticate the original executions or independently verify the roster matching. Repeated inputs may have different initial observations. Controller and execution conditions changed across runs, so differences cannot isolate the effect of a device or a single code change. The planned 6,300-episode evaluation would need fresh outcomes for every entry.

Revision 328 updates the Figure 3c timeline, its caption and Appendix F. The 55 files from `AirDive_ICML2027_evidence.zip` are preserved byte for byte. Its original README is now [EVIDENCE.md](EVIDENCE.md), with additional analysis commands and counting conventions. The matching [anonymous manuscript](AirDive_ICML2027.tex) comes from `AirDive_ICML2027_source.zip`. The checker only needs the main TeX file for comparison.

| Original artifact | SHA-256 |
| --- | --- |
| Evidence ZIP | `8223d04333146363a22e17745801e27dfc04dda7741333ff27ae28d8e6101d93` |
| Source ZIP | `28f2da8b790f01db7a046445bb2eab7c0515439f728b0dbe7e988313266c06e1` |
| Main TeX, LF endings | `2ff3996ae9e54686886729f240a021f609eff71f726090ab98acaa09ba0e202e` |
