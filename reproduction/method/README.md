# Fixed programs and episode counts in Figure 3

Run the check from the top of the evidence archive.

    python3 -IBS method/check.py --tex AirDive_ICML2027.tex

Each row joins to the row of the same number in parallel/results.csv. Only development run P enters this figure. A task code groups the standard and randomized configurations of a task when both exist. A program code identifies a distinct byte sequence for the controller, grouped by its SHA-256 digest. These two code spaces are independent. All 12 pairs use the same controller within each pair. This is compatible with task-specific logic. It says nothing about transfer to a new task.

The roster_entries field counts planned executions of a configuration across three seeds. The exact_input flag records an upstream match to one of those planned inputs by identifier, suite, task, seed, episode, dimension, merged task and step limit. All 54 match. The full protocol requires 6,300 fresh verdicts. No development outcome counts toward it. The anonymous table supports checking the grouping and the arithmetic. It does not include raw identities, programs or the complete roster for redoing the original join.

Figure 3b counts episodes, with each of the 46 episodes that requested segmentation in one cell. The rows indicate any mask cache hit and the columns any feature reuse, possibly on different calls. Eight episodes never requested segmentation and are outside the matrix. The marginal totals of 27 and 17 overlap in 15 episodes, so 29 distinct episodes used either form of reuse. The totals for individual calls in Appendix K have different denominators. Neither the overlap nor the call totals estimate a causal speedup.
