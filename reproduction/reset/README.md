# Comparing initial RGB images within a roster entry

Run `python3 -IBS check.py` from this directory. The script uses the Python standard library and reads only `inputs.csv`. Its JSON counts reconstruct Table 7. No simulator or network access is needed.

## What a row means

Each row represents one completed run in a separate input audit. The five letters identify groups sharing the same suite, configuration, seed and layout. The input column labels the configuration. A one in reference marks the designated reference within that group. Rows are arranged by group, reference status and token. Row order carries no execution information.

At the initial observation, before any action, each controller had a 640 by 480 head camera image with three color channels. The original audit compared SHA-256 digests of decoded RGB bytes. This release replaces each digest with a group-specific opaque token and retains the equality relation within the group. Compare tokens only inside a group. The other columns give the image dimensions and the gripper targets and measured openings at reset. Each reported value was constant across runs. A target and its measured value need not coincide.

## How to read the counts

For a group of n runs, there are n − 1 comparisons to its reference and n(n − 1)/2 unordered pairs. A pair differs if the two image tokens differ. For the five groups of 4, 4, 2, 2 and 2 runs, the nine reference comparisons are part of the fifteen total pairs. All fifteen pairs differ. Each node in the table is a run. A filled node marks its reference. Every edge joins a pair with unequal images. A failed exact match excludes this set from performance comparisons and variant selection.

## Limits

These comparisons share runs. They do not supply fifteen independent trials. An unequal digest establishes a difference somewhere in the image. It cannot identify the affected pixels, the magnitude or the cause. Even identical images would leave the rest of the scene unverified. This extract supports the counting analysis only. The original records, identifiers, program names, hardware identifiers, images, timing and outcomes are omitted. The checksum detects edits to the extract. It cannot authenticate a run, establish group membership independently or reconstruct a frame. No run here contributes to the development panel or the planned benchmark.
