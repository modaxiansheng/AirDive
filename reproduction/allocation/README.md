# One GPU, two different response tails

Figure 4 and Table 12 regroup the 54 recorded response times in revision B, measured on a single physical GPU. The split comes from a later execution plan. Applying the plan to an existing set of times changes neither the controller nor the device. This analysis counts no extra episodes and estimates no causal hardware effect.

Run `python3 -IBS allocation/check.py` from the evidence archive. Use `--tex path/to/AirDive_ICML2027.tex` to match the figure coordinates, table rows and numerical labels against the typesetting source.

Each zero-based row of groups.csv refers to the corresponding data row of comparison/matched.csv. D identifies the first 28 inputs retained on the development machine in the later schedule. C identifies the remaining 26 assigned to the cluster. The last field marks the first input in each planned process. This field describes the later schedule only. It does not establish a cold device or a cold model.

The original records were linked by suite, task configuration, seed, layout and step budget. We checked the local input identities and the digest of each start record and native response. We checked one physical GPU identifier for run B. The anonymized crosswalk then matched all 54 rows uniquely on dimension, binary success and the three response timestamps rounded to the nearest microsecond. The public tables are sufficient to recompute the descriptive results. They omit private hardware identifiers, images, complete simulation state and source logs.

Times are in seconds. Quantiles use linear interpolation in time, and the logarithmic axis applies only when drawing the figure. Every point is shown twice, once in its group and once in the combined row. The axis positions reflect feedback time. Vertical packing only avoids collisions.
