"""Recompute the two second-carry traces from published pinch points."""
from pathlib import Path
import csv
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1]


def _read(name):
    with (ROOT / "results" / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_measured_carry_endpoints_and_plot():
    raw = _read("carry-motion.csv")
    summary = _read("carry-runs.csv")
    html = (ROOT / "docs/carry.html").read_text(encoding="utf-8")
    traces = json.loads(re.search(
        r'<script id="near-data" type="application/json">([^<]+)</script>', html
    ).group(1))
    assert len(raw) == 55 and len(traces) == 2
    assert [r["mode"] for r in summary] == ["nominal-first", "hold-near"]
    for run, row, trace in zip("DE", summary, traces, strict=True):
        assert row["run"] == run
        data = [r for r in raw if r["run"] == run]
        assert len(data) == int(row["carry_steps"])
        assert row["end_mm"] == data[-1]["residual_mm"]
        assert row["native_success"] == "0" and float(row["score"]) == 15
        assert row["gate_pass"] == str(int(float(row["end_mm"]) <= 6))
        for i, step in enumerate(data, 1):
            assert int(step["phase_step"]) == i and int(step["step"]) == 140 + i
            assert 1 <= int(step["attempts"]) <= 5
            a, b = [[float(step[f"{key}_{axis}_mm"]) for axis in "xyz"]
                    for key in ("pinch", "target")]
            assert abs(math.dist(a, b) - float(step["residual_mm"])) < 3e-6
        assert trace == [float(s["residual_mm"]) for s in data[17:]]
    assert traces[0][0] == traces[1][0]
    assert traces[1][1] < 1 < 6 < min(traces[0])
    assert len(traces[1]) == 2


def test_grasp_visibility_and_missing_slip():
    html = (ROOT / "docs/carry.html").read_text(encoding="utf-8")
    data = json.loads(re.search(
        r'<script id="depth-data" type="application/json">([^<]+)</script>', html
    ).group(1))
    rows = _read("carry-visibility.csv")
    assert len(rows) == len(data) == 6
    assert [f["step"] for f in data] == [32, 55, 57, 140, 159, 161]
    for raw, frame in zip(rows, data):
        assert raw == {k: "" if v is None else str(v) for k, v in frame.items()}
        assert frame["slip_mm"] is None
        assert sum(frame[k] for k in ("supported", "occluded", "behind")) == frame["rays"]
    for grasp, anchors, shared in ((1, 517, 0), (2, 653, 226)):
        group = [r for r in data if r["grasp"] == grasp]
        assert [r["phase"] for r in group] == ["lift", "transport", "place"]
        assert all((r["anchors"], r["shared_lift_transport"]) == (anchors, shared) for r in group)
        assert shared / anchors < 0.40
