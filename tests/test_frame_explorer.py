"""The interactive comparison uses the published paired records verbatim."""
import json
from pathlib import Path

from scripts.verify_frame_extensions import load, quantile


def test_released_traces():
    docs = Path(__file__).resolve().parents[1] / "docs"
    script = (docs / "frame-data.js").read_text()
    data = json.loads(script.split("window.airFrameRuns = ", 1)[1].strip().removesuffix(";"))
    panels = load()
    assert set(data) == set(panels)
    page = (docs / "index.html").read_text()
    assert page.index("frame-data.js") < page.index("frame-explorer.js")
    for key, pairs in panels.items():
        assert f'<option value="{key}">' in page
        assert data[key] == [
            [a["task"], a["episode"], a["first_motion_ms"], b["first_motion_ms"],
             a["success"], b["success"]] for a, b in pairs
        ]
        assert all(all(row[4:]) for row in data[key])
        if key == "tasks":
            assert not any(r["ranked"] or r["preview_consumed"] for pair in pairs for r in pair)
        for i in (2, 3):
            times = sorted(row[i] for row in data[key])
            assert 0 < min(times) <= max(times) <= 200
            assert abs(.7 * times[13] + .3 * times[14] - quantile(times, .95)) < 1e-10
