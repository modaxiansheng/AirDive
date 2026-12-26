"""Check the site's offline two-view comparison against the 16 drawer layouts."""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def test_drawer_view_assignments():
    html = (ROOT / "docs/replays.html").read_text(encoding="utf-8")
    js = (ROOT / "docs/project.js").read_text(encoding="utf-8")
    assert 'id="twoViews"' in html and "#twoViews" in (ROOT / "docs/study-guide.md").read_text(encoding="utf-8")
    masks = json.loads(js.split("const matchedMasks = ", 1)[1].split(";", 1)[0])
    # Each pair contains Band followed by Off. Only these 16 layouts triggered a fit.
    records = {}
    for i in range(16):
        for k, label in enumerate(("Band", "Off")):
            base, direct = masks["A"][k][i], masks["add"][k][i]
            assert base == masks["refit"][k][i] and base in "sw" and direct in "SW"
            records[f"{i+1} {label}"] = (base == "s", direct == "S")

    def score(selected):
        stable = [row[name in selected] for name, row in records.items()]
        return sum(stable), sum(a and b for a, b in zip(stable[::2], stable[1::2]))

    assert score(()) == (28, 12)
    assert Counter(map(score, combinations(records, 2))) == {
        (26, 12): 1, (27, 12): 56, (28, 12): 378,
        (28, 13): 4, (29, 13): 56, (30, 14): 1,
    }
    panel = html.split('id="budgetPresets"', 1)[1].split("</div>", 1)[0]
    presets = re.findall(r'data-views="([^"]*)"', panel)
    assert [score(s.split(",")) for s in presets] == [(28, 12), (30, 14), (28, 13), (26, 12)]
