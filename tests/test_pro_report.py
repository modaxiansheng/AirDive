"""The PRO release can be audited using only the public evidence."""
import csv
import json

import pytest

from scripts import pro_report as p


def test_pro_data_and_manifests():
    rows, plans = p.verify()
    assert len(plans) == 14 and len(rows) == 8000
    assert [len(plans["pro800", i].splitlines()) for i in range(7)] == [115]*2 + [114]*5
    assert [len(plans["pro7200", i].splitlines()) for i in range(7)] == [1029]*4 + [1028]*3
    assert sum(r["cold"] for r in rows) == 14
    assert sum(r["cold"] and r["success"] for r in rows) == 13
    assert p.summary(rows) == dict(n=8000, success=6082, no_motion=501, no_segment=769,
                                   ranked=1016, p95_ms=pytest.approx(686.61333),
                                   early_wins=5069, wall_20s_wins=6024,
                                   episode_p95_s=pytest.approx(18.32339))
    groups = [p.summary(rows[i:i+50]) for i in range(0, 8000, 50)]
    assert sum(g["success"] == 0 for g in groups) == 27
    assert sum(g["success"] == 50 for g in groups) == 77
    assert [p.summary(rows[i:i+2000])["success"] for i in range(0, 8000, 2000)] == [
        1833, 1206, 1513, 1530]
    source = p.javascript(rows)
    assert source == (p.ROOT / "docs/pro-run.js").read_text()
    data = json.loads(source.split(" = ", 1)[1].rstrip(";\n"))
    assert data["keys"] == list(p.DIGESTS)
    for (flags, t, seconds), r in zip(data["rows"], rows, strict=True):
        assert (t is None) == (r["first_motion_ms"] is None)
        assert flags & 1 == r["success"] and (flags >> 1) & 1 == r["model_selected"]
        assert bool(flags & 4) == (r["first_nonclearing_ms"] is None)
        assert bool(flags & 8) == (t is not None and r["first_motion_ms"] <= 100)
        assert bool(flags & 16) == (r["episode_s"] <= 20)
        assert abs(seconds - r["episode_s"]) <= .000051


def test_wrong_axis_and_job_rejected():
    with (p.ROOT / "results/pro-object.csv").open() as f:
        r = next(csv.DictReader(f))
    with pytest.raises(ValueError, match="Wrong axis"):
        p.parse(r, axis="task")
    with pytest.raises(ValueError, match="digest"):
        p.parse(dict(r, episode=21), axis="object")
    with pytest.raises(ValueError, match="Wrong input"):
        p.parse(r)
