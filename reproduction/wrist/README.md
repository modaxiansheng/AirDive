# Instrumented overhead-view diagnostics

Run python3 -IB wrist/check.py from the extracted root. The paired camera position discrepancies are distances in millimeters between each reported camera center and the estimate obtained from the end effector and public camera mount. Each series includes step zero. Inputs A and B use the original standard and randomized mug layouts. C and D use the additional standard and randomized layouts. Plot the two columns against step for each input. The separate native verdict and score are recorded at episode end.

These four development episodes have extra instrumentation. They are excluded from the main panel and from the six initial follow-up pairs. The distances reproduce the chart and peaks. They do not supply raw poses, image timestamps, visual masks or ground truth for the camera. Use the separate AirDive-reproduction directory for the other analyses.
