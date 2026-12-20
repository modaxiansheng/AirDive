# Input reuse

Run from the archive root with Python 3.9 or newer.

    python3 -IBS history/check.py --tex AirDive_ICML2027.tex

The source check is optional. The verifier reads the three grouped CSV files. Their local source held all 6,300 roster entries and matched the suite, configuration, seed and layout index. Standard and randomized configurations remain distinct. These summaries omit identifiers, individual seeds, task names and outcomes.

- records.csv gives joint frequencies. Initial refers to four historical summaries. Expanded includes the initial records plus additional inventories. Trace-only entries have episode summaries with digests of commands, actions and gripper traces. Recent indicates a local development receipt. The other-seed flag indicates an exact record on at least one different seed for the same configuration and layout index. This flag may also be set on an exact match. Exact matches take precedence. The second group contains only entries with a different-seed record and no exact match. The residual group has neither. Assignments or errors alone cannot count as evidence of a completed run.
- configurations.csv groups identical configuration profiles. Zero through three give the number of layout indices with that many exact seed matches. The last column gives the number of configurations with the profile. Removing only exact matches eliminates a configuration if every index has three matches. The verifier independently recovers all three overlap groups from these counts.
- panel.csv describes how many of the first 40 and remaining 14 development inputs matched the initial and expanded inventories, excluding the panel's own run. One more input was identified in the second group. All 54 inputs lie in the full roster.

The original inventory used four strata. Listed includes 73 inputs designated for development or registration. Prior includes 3,950 other entries with a record. Uncertain covers 31 with an error or missing result. Unmatched covers the remaining 2,246. These labels are retained even after more evidence becomes available.

The four initial summaries yielded 4,003 matches. Development receipts added 17. The additional inventories contained 195 matches beyond the initial summaries, one already among the 17. The remaining 194 belonged to the original unmatched group. Equivalently, the expanded historical inventories cover 4,198 entries and the development receipts add 16. These input counts do not change either panel's results. Later diagnostic runs on already recorded inputs do not increase the union. No historical score is carried forward into a fresh benchmark evaluation.

The grouped files cannot authenticate the underlying evidence, establish which inputs guided decisions, recover the scene or prove the absence of prior exposure. They reproduce the arithmetic of the audit at one point in time. They are not a held-out performance estimate.
