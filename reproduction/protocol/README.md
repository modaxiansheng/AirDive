# Checking Section 5.1 and Appendix J

    python3 -IBS protocol/check.py --tex AirDive_ICML2027.tex

The tables contain the planned sampling scheme and published comparisons only. No results from a full AirDive run are included. Each listed seed has 2,100 planned scoring slots. There are 50 per task. The two configurations of each generalization task contribute 25 each. Each dimension receives one fifth of the total. Multiplying its slot count by its integer weight gives 1,200 per seed and 3,600 across three seeds. The mean is the weighted success total divided by 18,000. Development has a different sampling scheme. Applying these weights directly to the development episodes would be incorrect.

The reserve counts are capacities, not observations. Replacement requires evidence of a native simulator interruption. The same task and seed provide the next reserved layout, ordered by index. Failed trials with native verdicts count as failures. A reserve contributes its own measurements only. The check confirms the arithmetic and wording. It does not validate any execution or certify a platform submission.

The public counts were reconstructed from the per-task binary success rates in the PyRUA-Lean repository at revision ef8fe6c570445f99156707b451555f14b755f1d0. Files under integrations/xpolicylab/evaluation follow the pattern robodojo_summary_SOURCE.md. The public.csv rows give successes per dimension and seed.

- rgbd uses online planning, RGB-D and seeds 0, 1 and 2.
- rgb uses the online RGB setting on seed 0.
- rsi uses fixed RGB programs on seed 0, also used in development.
- official is the separate RoboDojo team report for seed 3. Its numbers do not enter the three-seed estimate.

The mean and population standard deviation use unrounded per-seed estimates. The released summaries do not support a paired comparison by executed layout or a first-motion comparison. They give no per-attempt account of substitutions.
