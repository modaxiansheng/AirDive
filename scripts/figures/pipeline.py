"""Render the AirDive motion diagram with NumPy and Matplotlib.
Run python3 pipeline.py pipeline.png alongside the data files. An optional
second argument points to the directory containing the recorded data.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as MplPath

ROOT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
NAVY, RED, GRAY, LIGHT = "#181C62", "#D71440", "#4B5265", "#B3B9C6"
W, H, DPI = 504, 130, 432
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Liberation Sans", "DejaVu Sans"]})
HALO = [pe.withStroke(linewidth=2.7, foreground="white")]


def data():
    with (ROOT / "crossover.csv").open(newline="") as f:
        g = {r["arm"]: r for r in csv.DictReader(f)
             if (r["task"], r["layout"], r["swap"]) == ("46", "1", "0")}
    assert set(g) == set("NKD")
    assert all(len({r[k] for r in g.values()}) == 1 for k in
               ("start_sha256", "camera_sha256", "prefix_sha256", "cans"))
    cans = sorted(json.loads(g["K"]["cans"]), key=lambda c: c["center"][1])
    assert len(cans) == 2 and all(c["name"] == "alphabet soup" for c in cans)
    colors = [c["rgb"][0] - c["rgb"][2] for c in cans]
    assert np.argmax(colors) == 1 and np.argmax([c["px"] for c in cans]) == 0
    picks = np.array([[float(g[a]["selected_" + j + "_mm"]) for j in "xy"]
                      for a in "NK"])
    assert np.allclose([c["lid_center"] for c in cans], picks / 1000)
    assert [json.loads(g[a]["contacts"]) for a in "NK"] == [
        ["tomato_sauce_1"], ["alphabet_soup_1"]]
    with (ROOT / "motion.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    hand = np.array([[float(r[j]) for j in ("x_mm", "y_mm", "z_mm", "finger_gap_mm")]
                     for r in rows])
    phases = np.array([r["phase"] for r in rows])
    assert len(rows) == int(g["K"]["steps"]) == 160
    assert rows[-1]["native"] == g["K"]["end_native"] == "1"
    assert np.linalg.norm(hand[phases == "grasp", :2].mean(0) - picks[1]) < 1
    assert [int(r["step"]) for r in rows] == list(range(1, len(rows)+1))
    return colors, hand, phases


def text(x, y, s, size=8.7, color=NAVY, bold=False, ha="center", **kw):
    ax.text(x, y, s, fontsize=size, ha=ha, va="center", color=color, zorder=11,
            weight="bold" if bold else "normal", **kw)


def line(pts, color=LIGHT, width=.6, style="-"):
    ax.plot(*zip(*pts), color=color, lw=width, ls=style, zorder=4)


def arrow(pts, color=NAVY, dashed=False):
    ax.add_patch(FancyArrowPatch(path=MplPath(pts), color=color, lw=1,
                 arrowstyle="-|>", mutation_scale=8, zorder=8,
                 linestyle=(0, (3, 2)) if dashed else "-"))


def frame(name, x, y, w):
    img = plt.imread(ROOT / name)
    h = w * img.shape[0] / img.shape[1]
    ax.imshow(img, extent=(x, x+w, y+h, y), interpolation="lanczos", zorder=3)


def select(colors):
    text(53, 8, "Put soup in the basket", 9.6, NAVY, True)
    frame("initial.png", 2, 19, 103)
    text(175, 8, "Reassign in one frame", 9.6, NAVY, True)
    line([(118, 18), (233, 18)])
    for x, word in [(182, "Left"), (218, "Right")]:
        text(x, 26, word, 8.5, GRAY, True)
    for y, field, entries in [(40, "Local", ["Soup", "Soup"]),
                               (54, "Lid R − B", [f"{v:+.2f}".replace("-", "−") for v in colors]),
                               (68, "Joint", ["Sauce", "Soup"])]:
        text(118, y, field, 8.6, GRAY, False, "left")
        for j, entry in enumerate(entries):
            chosen = (y == 40 and j == 0) or (y == 68 and j == 1)
            text(182 + 36*j, y, entry, 8.7, RED if y == 40 and chosen else NAVY, chosen)
    arrow([(106, 40), (116, 40)])
    line([(118, 79), (233, 79)])
    text(118, 94, "If unresolved", 8.4, GRAY, False, "left")
    text(118, 107, "Overhead", 8.7, NAVY, True, "left")
    frame("look.png", 174, 84, 59)
    arrow([(233, 68), (249, 68)])
    arrow([(234, 104), (241, 104), (241, 70)], GRAY, True)


def trajectory(hand, phases):
    text(317, 8, "Execute the grasp", 9.6, NAVY, True)
    cloud = np.loadtxt(ROOT / "cloud0.csv", skiprows=1, delimiter=",")
    x, y, z = cloud[:, :3].T

    def project(x, y, z):
        return (310 + .195 * (.95*y - .52*x),
                104 + .195 * (.45*x + .10*y - .96*z))

    order = np.argsort(.49*x + .17*y + z)
    u, v = project(x, y, z)
    ax.scatter(u[order], v[order], s=1.18, c=cloud[order, 3:]/255, lw=0, zorder=3)
    # The camera cloud uses table-relative heights. Hand z is in world mm.
    x, y, z = hand[:, :3].T
    u, v = project(x, y, z - 425.495)
    ax.plot(u, v, color=NAVY, lw=1.4, path_effects=HALO, zorder=5)
    for phase, name, dx, dy in [("grasp", "Grasp", 0, 24),
                                 ("lift", "Lift", -12, -9),
                                 ("place", "Place", 0, -18)]:
        i = np.flatnonzero(phases == phase)[-1]
        ax.scatter(u[i], v[i], s=18, ec="white", lw=.7, color=RED, zorder=8)
        text(u[i]+dx, v[i]+dy, name, 8.5, NAVY, True, path_effects=HALO)
    arrow([(380, 68), (391, 68)])


def feedback(hand, phases):
    text(449, 8, "Check after lift", 9.6, NAVY, True)
    text(395, 25, "Finger gap (mm)", 8.5, GRAY, False, "left")
    # Show a continuous window of the exact same execution.
    start = np.flatnonzero(phases == "grasp")[0] - 5
    stop = np.flatnonzero(phases == "lift")[-1]
    x = lambda i: 410 + 84 * (i - start)/(stop - start)
    y = lambda v: 39 + 1.8 * (80 - v)
    for tick in (80, 60):
        text(405, y(tick), str(tick), 8.5, GRAY, False, "right")
        line([(410, y(tick)), (494, y(tick))])
    test = np.flatnonzero(phases == "test lift")
    l, r = x(test[0]-.5), x(test[-1]+.5)
    ax.add_patch(Rectangle((l, 35), r-l, 40, fc="#E3E5F0", ec="none", zorder=2))
    text((l+r)/2, 52, "Test lift", 8.2, NAVY, True, path_effects=HALO)
    i = np.arange(start, stop + 1)
    ax.plot(x(i), y(hand[i, 3]), lw=1.6, color=NAVY, zorder=7)
    for j in [start, stop]:
        text(x(j), 84, str(j+1), 8.5, GRAY)
    text(455, 84, "Step", 8.5, GRAY)
    line([(395, 94), (502, 94)])
    arrow([(401, 105), (416, 105)])
    text(421, 105, "Continue", 8.7, NAVY, True, "left")
    arrow([(401, 119), (416, 119)], GRAY, True)
    text(421, 119, "Retry if eligible", 8.6, GRAY, False, "left")


if __name__ == "__main__":
    colors, hand, phases = data()
    fig = plt.figure(figsize=(W/72, H/72), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    select(colors)
    trajectory(hand, phases)
    feedback(hand, phases)
    fig.savefig(sys.argv[1], dpi=DPI, facecolor="white", metadata={"Software": "AirDive"})
    plt.close(fig)
