# Recompute scores on a clean computer

Extract the package, keep the internal directory structure intact, and run the following from the directory containing `scripts/` and `results/`. Python 3.9 or later is sufficient. No model downloads, simulator, GPU, credentials or network access are needed.

```sh
python3 -IBS scripts/reproduce_scores.py
python3 -IBS scripts/reproduce_scores.py --json > scores.json
```

The first command prints a short table. The JSON report also includes the three paired controller comparisons, per-suite Base and per-perturbation PRO and Plus counts, first-ten Long counts by task and randomized RoboTwin exclusions. A nonzero exit indicates that required data or checks failed. Restore the original files before retrying.

The script checks SHA-256 digests of nine CSVs, normalizing line endings for Windows checkouts. It checks record keys, counts, valid outcomes, discordant pairs and expected totals. When `docs/paper/AirDive-TR-sources.zip` is present, the script also verifies its internal manifest without extracting or executing its contents. It compares the episode scores to the report and adds the `report` section to JSON. To require a report in a smaller package, give the archive path explicitly.

```sh
python3 -IBS scripts/reproduce_scores.py --root . --report AirDive-TR-sources.zip --json
```

## Reading the outputs

- The full Joint series records 1,905/2,000 on Base and 6,483/8,000 on PRO. The paired reference for both is Original. On the 280-job Plus development panel the reference is Q4. Compare the same jobs only. Q4's second panel has other inputs.
- The 100 ms count requires both observed motion within 100 ms and eventual success. Missing times receive no credit. LIBERO-90 retains all 4,500 starts, including 262 interrupted trials. Randomized RoboTwin uses 225 scored outcomes from 329 candidates, with 50 expert rejections and 54 technical exceptions. The archive's separate clean single-seed result comes from group counts, with one initialization error outside the 49 scored tasks.
- The report's A/B/P RoboDojo rows are 54-configuration development panels. The incomplete formal run and its separate supplement belong to `results/robodojo-snapshot/` and use their own `check.py`. There is no final formal benchmark score. The 16-layout camera diagnostic counts a layout only if both masked inputs pass. Its 32 executions per controller do not supply 32 independent layouts.
- External Long results are author-reported. K9D-v2 counts use corresponding start indices. Neither comparison establishes equal observations. These checks reproduce the published arithmetic and cannot verify unshipped sensor frames, policies or simulator judgments.
