"""Check the paired table, including unsuccessful and censored starts."""
import csv
from hashlib import sha256
from pathlib import Path

import pytest
from scripts import check_base_replay as report


def test_native_inputs_and_outcomes():
    pairs = report.read_pairs()
    assert len(pairs) == len({x["input_sha"] for x, y in pairs}) == 2000
    assert sha256(report.SOURCE.read_bytes()).hexdigest() == report.DIGEST
    assert report.VIEW.read_bytes() == report.view(pairs).encode()
    assert all(a["skill"] == b["skill"] for a, b in pairs)
    assert sum(a["native_sha"] == b["native_sha"] for a, b in pairs) == 1950
    assert [(a["suite"], a["task"], a["episode"], b["success"]) for a, b in pairs
            if a["success"] != b["success"]] == [("libero_goal", 5, 18, 1)]


def test_replay_timing_and_limits():
    older, newer = zip(*report.read_pairs())
    a, b = map(report.summarize, (older, newer))
    assert [a["wins"], b["wins"]] == [1905, 1906]
    assert [a["ranking_used"], b["ranking_used"]] == [53, 4]
    assert [a["cold"], b["cold"]] == [14, 10]
    for key, p95, timely, missing in (
        ("motion_ms", [101.83, 74.72], [1805, 1892], 0),
        ("progress_ms", [1521.16, 1537.88], [1165, 1251], 3),
    ):
        assert [round(r[key]["p95"], 2) for r in (a, b)] == p95
        assert [r[key]["timely_wins"] for r in (a, b)] == timely
        assert all(r[key]["missing"] == missing for r in (a, b))
    assert [round(x["full_p95_s"], 2) for x in (a, b)] == [18.08, 18.22]
    tail = [r for r in newer if (r["progress_ms"] or 0) > 1000]
    assert len(tail) == 147 and all(r["clear_steps"] == 20 for r in tail)
    assert {(r["suite"], r["task"]) for r in tail} == {("libero_10", i) for i in (0, 1, 7)}


def test_missing_events_sort_last():
    assert report.p95([1.] * 19 + [None]) is None
    assert report.p95(list(range(21)) + [None]) == pytest.approx(19.95)
    assert report.p95([None]) is None


@pytest.mark.parametrize("key,bad", [
    ("input_sha", "0"*64), ("position", "33"), ("motion_ms", "nan"),
    ("command_ms", ""), ("progress_ms", "0.1"), ("holds", "1"), ("success", "2"),
])
def test_reject_malformed_row(tmp_path: Path, key, bad):
    with report.SOURCE.open(newline="") as f:
        items = list(csv.DictReader(f))
    items[1][key] = bad
    path = tmp_path / "changed.csv"
    with path.open("w", newline="") as f:
        fields = csv.DictWriter(f, fieldnames=list(items[0]))
        fields.writeheader()
        fields.writerows(items)
    with pytest.raises(ValueError):
        report.read_pairs(path)
