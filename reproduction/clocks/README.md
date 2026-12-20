# Two timing intervals and a separate retest

Run the root verifier or use this command from the archive root.

    python3 -IBS clocks/check.py --tex AirDive_ICML2027.tex

The optional source argument points to the editable paper. The script reads the TeX as plain text. It requires no LaTeX installation. The data are small anonymized summaries. It cannot validate raw camera poses, reconstruct all actions or prove that an action helped.

Each row of calls.csv corresponds to the same row in comparison/matched.csv. A is the original and B the revised development run. Durations use integer microseconds, rounded independently. Setup covers the per-episode preparation and reset recorded by the simulator harness. Each full control call includes loading the task source and obtaining the native verdict. The sum excludes setup, model startup and gaps between calls. It cannot estimate wall time under parallel scheduling.

The stricter response clock starts inside the control call when the session is constructed. The events are first dispatch, first changed target and first qualifying return on the same coordinate and step as a changed command. Missing response times never qualify. An event at exactly five seconds is late. Percentiles use the available events. The denominators for timely counts and success include every trial.

The first channel labels in B summarize an independent prefix check of the underlying joint and gripper traces. An arm takes precedence if a qualifying arm coordinate is present. A gripper-only event with a closure followed by a new opening target before the next pose command has a reversal flag. We retained these movements. These fields support counts and cross-checks. Verifying the underlying coordinates would require full logs.

Figure 3c uses the separate revised, randomized mug retest from AirDive-reproduction/revisions.csv. Its axis begins at x = 112 pt, with 62 pt per second. The setup box is schematic. This example is excluded from both 54-input aggregates.
