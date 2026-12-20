# A complete parallel development run

These 54 rows are a new evaluation of the same previously exercised inputs as A and B. They do not contribute to a full benchmark evaluation. P uses the same control files across execution sites. P also differs from B in its shared client and four task files. Changes in success cannot isolate one component or a device effect.

Run `python3 -IBS parallel/check.py` from the extracted evidence package. To check the complete table, figure coordinates and selected claims, append `--tex /path/to/AirDive_ICML2027.tex`. The root check also validates the exact manuscript hash.

Each row matches a zero-based row in comparison/matched.csv and allocation/groups.csv. We verified every raw start and native verdict and matched them against the original suite, configuration, seed, layout and action budget before assigning anonymous row numbers. Device codes preserve equality of the recorded physical device identifiers within this run only. Process codes distinguish the seven four-input processes on D and the fifteen one- or two-input processes on C. Fifteen cluster processes used fourteen distinct GPU identifiers. No field measures concurrent occupancy. The first position in a process is recorded in allocation/groups.csv and follows model startup.

- changed_task_file marks a difference from B in the hash of the selected task program. An unchanged file does not imply identical behavior across revisions.
- success is the native binary verdict. All entries have measured motion. The three times are monotonic durations since session construction, rounded to microseconds. Computations interpolate individual feedback times before rounding to milliseconds. Deadline coverage always uses a strict five-second cutoff.
- object_classification identifies the one task that accounted for 198 of 357 image-feature reuses. requests, cache_hits and calls count exact mask queries, result hits and backend invocations. encoded and reused refer to separate events at the image-encoding interface. geometry_queries and geometry_hits count geometric lookups and hits. The quantities at different interfaces cannot be added to estimate work avoided or seconds saved.
- Figure 9 uses the two late records in increasing order of feedback time. The first is the tile game, the second is conveyor matching. These labels were checked against the local task identifiers before anonymization.

The archive contains descriptive data and arithmetic checks. It omits raw images, trajectories, hardware identifiers, model weights, simulator state and the full native receipts.
