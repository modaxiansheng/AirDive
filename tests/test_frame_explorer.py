"""The interactive comparison uses the published paired records verbatim."""
import json
from pathlib import Path

from scripts.frame_explorer import OUT, render, tables
from scripts.verify_frame_extensions import quantile


def test_released_traces():
    script = OUT.read_text()
    panels = tables()
    assert script == render(panels)
    data = json.loads(script.split("window.airFrameRuns = ", 1)[1].strip().removesuffix(";"))
    assert set(data) == {"reference", "starts", "tasks", "remaining"}
    page = (Path(OUT).parent / "archive.html").read_text()
    assert page.index("frame-data.js") < page.index("frame-explorer.js")
    for key, pairs in panels.items():
        assert f'<option value="{key}">' in page
        assert len(data[key]) == len(pairs) == (20 if key == "remaining" else 15)
        for i in (2, 3):
            times = sorted(row[i] for row in data[key])
            assert 0 < min(times) <= max(times) <= 200
            position = .95 * (len(times) - 1)
            index = int(position)
            value = times[index] + (times[index + 1] - times[index]) * (position - index)
            assert abs(value - quantile(times, .95)) < 1e-10
    roster = [(r[0], r[1]) for k in ("reference", "tasks", "remaining") for r in data[k]]
    assert sorted(roster) == [(i, j) for i in range(10) for j in range(8, 13)]
