"""Verify native scores, roster identity, clock ordering and all 280 marks."""
from collections import Counter
import csv
import json

import pytest

from scripts import plus_report as p


def test_sample_including_failures():
    rows = p.load()
    counts = p.metrics(rows)
    assert counts["n"] == 280
    assert counts["outcomes"] == {"success": 197, "no_match": 48, "unmet": 26, "stalled": 9}
    assert counts["fast_success"] == 71 and counts["hold_only_motion"] == 5
    assert counts["no_motion"] == 28 and counts["no_segment"] == 33
    assert round(counts["motion_p95_ms"], 2) == 514.62
    assert round(counts["episode_median_s"], 2) == 16.26
    assert Counter(r["suite"] for r in rows) == {s: 70 for s in p.SUITES}
    assert Counter(r["change"] for r in rows) == {s: 40 for s in p.CHANGES}
    assert [sum(r["success"] for r in rows if r["change"] == c)
            for c in p.CHANGES] == [21, 24, 24, 30, 31, 32, 35]


def test_chart_traceability():
    rows = p.load()
    source = p.payload(rows)
    assert source == p.CHART.read_text()
    grid = json.loads(source.split("=", 1)[1].rstrip(";\n"))["rows"]
    lookup = {row["id"]: row for row in rows}
    for y, line in enumerate(grid):
        for x, cell in enumerate(line):
            row = lookup.pop(cell[8])
            assert (row["suite"], row["change"], row["base_task"]) == (
                p.SUITES[x//10], p.CHANGES[y], x % 10)
            assert [row["task"], p.OUTCOMES.index(row["outcome"]), row["steps"], row["holds"]] == cell[:4]
    assert not lookup


@pytest.mark.parametrize("field,value", [
    ("task", "999"), ("first_segment_ms", ""), ("first_motion_ms", "nan"),
    ("request_ms", "-0.1"), ("id", "0"*16), ("success", "0"),
    ("base_task", "10"), ("steps", "900"), ("record_sha256", "bad"),
])
def test_detect_altered_trials(field, value):
    with p.DATA.open() as f:
        row = next(csv.DictReader(f))
    row[field] = value
    job = json.loads(p.ROSTER.read_text().splitlines()[0])
    with pytest.raises(ValueError):
        p.parse(row, job)


def test_grid_cannot_hide_missing_or_repeated_cells():
    with p.DATA.open() as f:
        raw = list(csv.DictReader(f))
    jobs = [json.loads(line) for line in p.ROSTER.read_text().splitlines()]
    with pytest.raises(ValueError, match="Incomplete"):
        p.validate(raw[:-1], jobs)
    with pytest.raises(ValueError, match="Repeated trial"):
        p.validate(raw[1:]+raw[1:2], jobs[1:]+jobs[1:2])
    raw[0]["base_task"] = str((int(raw[0]["base_task"]) + 1) % 10)
    with pytest.raises(ValueError, match="Repeated grid"):
        p.validate(raw, jobs)
