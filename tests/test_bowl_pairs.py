"""Check the complete public, model-free bowl experiment without the simulator."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import pytest

from scripts import bowl_pairs as b


RESULTS = Path(__file__).parents[1] / "results" / "bowl-pairs.csv"


def test_schedule_and_commitments():
    with RESULTS.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    grouped = defaultdict(dict)
    for (uid, side, job), row in zip(b.schedule(), rows, strict=True):
        assert (uid, side) == (row["uid"], row["side"])
        assert all(str(value) == row[key] for key, value in job.items())
        assert row["success"] == "1" and row["failure"] == ""
        assert 0 < float(row["first_motion_ms"]) < 1000*float(row["elapsed_s"])
        assert int(row["steps"]) > 0
        for key, value in row.items():
            if key.endswith("_sha256"):
                assert all(len(bytes.fromhex(x)) == 32 for x in value.split("|"))
        assert len(row["overhead_sha256"].split("|")) == int(row["renders"])
        grouped[uid][side] = row
    assert len(grouped) == 6
    for i, pair in enumerate(grouped.values()):
        assert "".join(pair) == ("AB" if i % 2 == 0 else "BA")
        x, y = pair["A"], pair["B"]
        for key in ("rgbd_sha256", "state_sha256", "language_sha256",
                    "command_sha256", "feedback_sha256", "steps"):
            assert x[key] == y[key]
        assert int(x["renders"]) == (2 if i < 4 else 1)
        assert int(y["renders"]) == 1
        assert set(x["overhead_sha256"].split("|")) == {y["overhead_sha256"]}
        assert int(y["extra_views"]) == int(i < 4)
        assert int(y["reused_locations"]) == (2 if i < 4 else 1)
    for cohort, expected in [(rows[:8], [409.52, 253.15]), (rows[8:], [230.47, 195.88])]:
        times = {s: [float(row["first_motion_ms"]) for row in cohort if row["side"] == s]
                 for s in "AB"}
        assert [round(median(times[s]), 2) for s in "AB"] == expected


def test_cli_default_only_lists_inputs(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["bowl_pairs"])
    b.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows == [dict(uid=u, side=s, job=j) for u, s, j in b.schedule()]


def test_preserve_existing_output(tmp_path):
    with pytest.raises(FileExistsError):
        b.run(tmp_path)


def test_no_motion_is_missing_and_not_success():
    row = b.compact(dict(uid="case", arm="A", job={}, steps=0, success=False,
                         failure="declined", motion=None, full_s=1, cache=None,
                         start=dict(vision="v", state="s", language="l"),
                         actions=[], frames=[]))
    assert row["first_motion_ms"] is None and row["success"] == 0
    assert row["renders"] == 0 and row["failure"] == "declined"


def test_packaged_runner_reproduction():
    with RESULTS.open() as ref, RESULTS.with_name("bowl-reproduction.csv").open() as replay:
        original, repeated = list(csv.DictReader(ref)), list(csv.DictReader(replay))
    assert len(original) == len(repeated) == 12
    assert sum(int(row["steps"]) for row in repeated) == 1328
    for a, b in zip(original, repeated, strict=True):
        assert a.keys() == b.keys()
        for key in a:
            if key in ("first_motion_ms", "elapsed_s"):
                assert float(b[key]) > 0
            else:
                assert a[key] == b[key]
    for group, expected in [(repeated[:8], [419.52, 270.58]), (repeated[8:], [227.29, 199.14])]:
        assert [round(median(float(r["first_motion_ms"]) for r in group
                             if r["side"] == s), 2) for s in "AB"] == expected
