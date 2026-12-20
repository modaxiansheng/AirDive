# Reproducing Figure 3c

    python3 -IBS timeline/check.py --tex AirDive_ICML2027.tex

The data source is AirDive-reproduction/revisions.csv, selecting Mugs randomized with condition revised. This separate retest has no effect on A, B, P or any full evaluation.

The setup box precedes the clock and is schematic. Only the horizontal event axis is quantitative, starting at session construction and scaled at 62 points per second. The first dispatch precedes the first target departure that meets the threshold. Hold describes this initial command relative to the threshold. The interval before the first target change can include controller work. It does not measure physical stillness or time that could necessarily be removed.

The first qualifying return is the first step on which a target and its measurement on the same coordinate both meet the displacement thresholds. The separate native verdict reflects the whole episode. The 678 steps are an action count, not a wall-clock duration. The release supports checking event times, the step number, the outcome, and the plotted coordinates. It does not contain a complete sequence of joint states.

The script uses integer microseconds for the intervals and rounds only for display. Independently rounded time labels may differ by one millisecond from the rounded difference. The returned values describe this one case and should not be used as aggregate statistics.
