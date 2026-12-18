import json
from pathlib import Path

from scripts.verify_controls import verify


def test_public_record_and_figure_agree():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "results/paired-controls.json").read_text())
    source = (root / "docs/paired-data.js").read_text().strip()
    assert source.startswith("window.AirDiveControls=") and source.endswith(";")
    assert json.loads(source.split("=", 1)[1][:-1]) == data
    result = verify(data)
    assert all(r["warm_groups"] == 5 for r in result.values())
    for panel, (n, ms) in {"base": (5, -71.69), "pro": (4, -33.65)}.items():
        row = result[panel]
        assert row["successes"]["live"] == row["successes"]["barrier"] == 4
        pair = row["warm_live_minus_control"]["barrier"]["task_progress_ms"]
        assert pair["pairs"] == n and round(pair["median"], 2) == ms
