"""One frame and 48 matched starts. Run python3 first.py panorama.png.
Requires NumPy, Matplotlib, and the adjacent crossover.csv and cloud0.csv.
An optional second argument points to the directory containing these data.
"""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
NAVY, RED, GRAY, LIGHT = "#181C62", "#D71440", "#4B5265", "#B3B9C6"
W, H, DPI = 504, 148, 432
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Liberation Sans", "DejaVu Sans"]})


def read_matches():
    groups = {}
    with (ROOT / "crossover.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(int(row[k]) for k in ("scene", "seed", "swap", "task"))
            group = groups.setdefault(key, {})
            assert row["arm"] not in group
            group[row["arm"]] = row
    assert len(groups) == 48
    for g in groups.values():
        assert set(g) == set("NKD")
        assert all(len({r[k] for r in g.values()}) == 1 for k in
                   ("start_sha256", "camera_sha256", "prefix_sha256", "cans"))
        assert [int(g[a]["extra"]) for a in "NKD"] == [0, 0, 1]
    outcomes = [tuple(int(g[a]["end_native"]) for a in "NKD")
                for g in groups.values()]
    # Keep all three outcomes of each trial in a single column.
    outcomes = np.array(sorted(outcomes, reverse=True)).T
    n, k, d = outcomes
    assert np.array_equal(outcomes.sum(1), [12, 40, 44])
    assert ((k > n).sum(), (k < n).sum()) == (29, 1)
    assert np.all(d >= n) and np.all(d >= k)
    return groups[(1, 1, 0, 46)], outcomes


def label(x, y, s, size=9, color=NAVY, bold=False, ha="center", **opts):
    return ax.text(x, y, s, fontsize=size, ha=ha, va="center", color=color,
                   weight="bold" if bold else "normal", zorder=12, **opts)


def line(pts, color=LIGHT, lw=.55):
    ax.plot(*zip(*pts), color=color, lw=lw, solid_capstyle="butt", zorder=6)


def scene(g):
    assert [int(g[a]["end_native"]) for a in "NK"] == [0, 1]
    assert [json.loads(g[a]["contacts"]) for a in "NK"] == [
        ["tomato_sauce_1"], ["alphabet_soup_1"]]
    picks = np.array([[float(g[a]["selected_" + d + "_mm"]) for d in "xy"]
                      for a in "NK"])
    centers = np.array([c["center"] for c in json.loads(g["N"]["cans"])]) * 1000
    delta = picks[1] - picks[0]
    shift = np.linalg.norm(delta)
    assert round(shift, 1) == 108.2
    cloud = np.loadtxt(ROOT / "cloud0.csv", skiprows=1, delimiter=",")
    dist = np.linalg.norm(cloud[:, None, :2] - centers, axis=-1)
    cloud = cloud[(dist.min(1) < 37) & (cloud[:, 2] > 5) & (cloud[:, 2] < 125)]

    # Orthographic projection. Align horizontal with the measured XY shift.
    # Display both XY annotations at the same lid-plane reference height.
    along = delta / shift
    depth = np.array([along[1], -along[0]])
    xy = cloud[:, :2] - picks.mean(0)
    u, v, z = xy @ along, xy @ depth, cloud[:, 2]
    cos_a, sin_a = .8, .6
    idx = np.argsort(v * cos_a + z * sin_a)
    xmid, ylid, scale = 94, 48, .97
    x = xmid + scale * u
    y = ylid + scale * (sin_a * v - cos_a * (z - 90))
    ax.scatter(x[idx], y[idx], s=2.6, c=cloud[idx, 3:] / 255, lw=0, zorder=3)
    a, b = xmid + scale * ((picks - picks.mean(0)) @ along)
    label(a, 9, "Original", 10.5, NAVY, True)
    label(b, 9, "Same image", 10.5, NAVY, True)
    label(a, 139, "Sauce", 10, RED, True)
    label(b, 139, "Soup", 10, NAVY, True)
    halo = [pe.withStroke(linewidth=3.3, foreground="white")]
    arrow = FancyArrowPatch((a + 10, ylid), (b - 10, ylid), arrowstyle="-|>",
                            mutation_scale=10, lw=1.25, color=NAVY, zorder=7)
    arrow.set_path_effects(halo)
    ax.add_patch(arrow)
    label(xmid, ylid - 10, f"{shift:.1f} mm", 9.2, NAVY, True, path_effects=halo)
    for pos, marker, color in ((a, "x", RED), (b, "+", NAVY)):
        for weight, c in ((4.3, "white"), (2.2, color)):
            ax.plot(pos, ylid, marker=marker, ms=11, mew=weight, c=c, zorder=10)


def paired(outcomes):
    n, k, d = outcomes
    left, pitch = 264, 3.6
    ys = [46, 78, 110]
    label(205, 9, "Successes across 48 matched starts", 10.5, NAVY, True, "left")
    line([(205, 21), (500, 21)])
    label(449, 30, "Total", 8.5, GRAY)
    label(483, 30, "View gain", 8.5, GRAY)
    for r, (name, row, y) in enumerate(zip(("Original", "Same image", "Overhead"),
                                           outcomes, ys)):
        label(205, y, name, 9.1, NAVY, r == 1, "left")
        for j, success in enumerate(row):
            x = left + j * pitch
            if success:
                ax.add_patch(Rectangle((x + .24, y - 6), pitch - .48, 12,
                                       fc=NAVY, ec="none"))
            else:
                ax.add_patch(Rectangle((x + .55, y - 5.7), pitch - 1.1, 11.4,
                                       fc="white", ec=LIGHT, lw=.53))
        label(449, y, str(row.sum()), 11, NAVY, True)
        label(483, y, f"+{(d-row).sum()}" if r < 2 else "–",
              11, RED if r < 2 else GRAY, r < 2)

    wins = np.flatnonzero(k > n)
    loss, = np.flatnonzero(k < n)
    assert np.all(np.diff(wins) == 1)
    x = left + (loss + .5) * pitch
    line([(x, 53), (x, 71)], RED, 1.15)
    label(x - 4, 62, "1 lost", 8.5, RED, True, "right")
    x0, x1 = left + pitch * wins[0] + 1, left + pitch * (wins[-1] + 1) - 1
    line([(x0, 65), (x0, 62), (x1, 62), (x1, 65)], NAVY, .7)
    label((x0+x1)/2, 62, f" {len(wins)} gained ", 8.5, NAVY, True,
          bbox=dict(facecolor="white", edgecolor="none", pad=0))
    line([(205, 126), (500, 126)])
    label(205, 139, "One column per start", 8.6, GRAY, False, "left")
    for x, text, fill in [(340, "Success", NAVY), (429, "Failure", "white")]:
        ax.add_patch(Rectangle((x, 134.5), 5, 9, fc=fill,
                               ec=GRAY if fill == "white" else fill, lw=.6))
        label(x+9, 139, text, 8.6, GRAY, False, "left")


if __name__ == "__main__":
    example, results = read_matches()
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    scene(example)
    line([(191, 2), (191, 146)], "#CAD0D9", .65)
    paired(results)
    fig.savefig(sys.argv[1], dpi=DPI, facecolor="white", metadata={"Software": "AirDive"})
    plt.close(fig)
