import csv
from hashlib import sha256
from pathlib import Path

import pytest

from scripts import report


def examples():
    rows = []
    for name, groups in report.SIZES.items():
        for group, count in groups.items():
            for i in range(count):
                continuous = name == "dm_control"
                rows.append(dict(benchmark=name, group=group,
                                 uid=sha256(f"{name}:{group}:{i}".encode()).hexdigest()[:16],
                                 policy_s="3", with_setup_s="4", mean_reward=".2" if continuous else "",
                                 success="" if continuous else str(int(i == 0)),
                                 first_motion_ms="" if i else "100"))
    return rows


def test_accounting():
    summaries = list(report.compute(examples()))
    base = summaries[0]
    assert base["episodes"] == 40 and base["successes"] == 1
    assert base["no_motion"] == 39 and base["first_motion_p95_ms"] == 100
    assert base["success_with_motion_100ms_n"] == 1
    assert report.quantile([0, 20, 40], .95) == 38


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "late", "invalid"])
def test_reject_invalid_ledger(mutation):
    rows = examples()
    if mutation == "duplicate":
        rows[1] = rows[0]
    if mutation == "missing":
        rows.pop()
    if mutation == "late":
        rows[0]["first_motion_ms"] = "3100"
    if mutation == "invalid":
        rows[0]["success"] = ""
    with pytest.raises(ValueError):
        list(report.compute(rows))


def test_published_summary():
    with (report.ROOT/"results/episodes.csv").open(newline="") as f:
        text = report.render(list(csv.DictReader(f)))
    assert text == (report.ROOT/"results/AirDive-results.csv").read_text()
