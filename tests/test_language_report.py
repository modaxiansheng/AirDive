import json
from pathlib import Path

import pytest
from airdive.language import roles
from airdive.report import read, stats, distribution
from airdive.run import digest
from scripts.compare import compare, overlap, overlap_summary
from scripts.results import object_coverage


def test_zero_example_roles():
    assert roles("please grab a green cup and put it into a tray") == ("pick", ["a green cup","a tray"])
    assert roles("put both the pen and the eraser in the box", 1) == ("pick", ["the eraser","the box"])
    assert roles("Use one arm to press the switch.") == ("press", ["the switch"])
    assert roles("push the parcel toward the exit") == ("push", ["the parcel","the exit"])
    assert roles("reverse their order") == (None, [])


def test_denominator_and_matching(tmp_path):
    jobs = [dict(suite="s",task=i) for i in range(3)]
    for mode, offset in (("stream",1), ("serial",2)):
        root = tmp_path / mode
        root.mkdir()
        cfg = dict(jobs=jobs,mode=mode,size=448,weights="same",code="abc",max_plans=1,device="5")
        (root/"schedule.json").write_text(json.dumps(cfg))
        row = dict(job=jobs[0],mode=mode,result={"success":False},steps=2,seconds=offset,
                   end_to_end_s=offset+1, first_move_ms=offset*10, moves=[],
                   plans=[dict(text="action",model="model",total_ms=100)])
        (root/(digest(jobs[0])+".json")).write_text(json.dumps(row))
        row.update(job=jobs[1],error="test")
        (root/(digest(jobs[1])+".json")).write_text(json.dumps(row))
        counts = stats(read(root)[1].values())
        assert counts["errors"] == counts["missing"] == counts["complete"] == 1
        assert counts["scheduled"] == 3
    report = compare(tmp_path/"stream",tmp_path/"serial")
    assert report["paired"]["n"] == 1
    assert report["same_actions"]["control_s"]["speedup"] == 2.
    assert distribution([5,2,None,4,1]) == {"n":4,"median":3.,"p95":5}
    with pytest.raises(ValueError):
        compare(tmp_path/"serial",tmp_path/"stream")


def test_overlap_compares_only_accepted_first_approaches():
    p = dict(start_ms=10, total_ms=90, at_step=0)
    m = dict(start_ms=30, end_ms=50, phase="approach", at_step=0)
    row = dict(plans=[p], moves=[m])
    serial = dict(plans=[p], moves=[dict(m, start_ms=110, end_ms=135)])
    invalid = dict(plans=[dict(p, rejected="bad box")], moves=[m])
    assert overlap(row) == (70, 20)
    assert overlap(serial) == (0, 0)
    assert overlap(dict(row, moves=[dict(m, end_ms=123)])) == (70, 70)
    assert overlap(invalid) is None
    assert overlap(dict(row, moves=[dict(m, at_step=1)])) is None
    summary = overlap_summary([(row, serial), (row, invalid)])
    assert summary["stream"]["command_lead_ms"]["n"] == 1
    assert summary["serial"]["approach_during_decoding_ms"]["median"] == 0


def test_object_coverage_never_turns_unattempted_trials_into_failures(tmp_path):
    jobs = [dict(variant="base", suite="libero_object", seed=1, episode=1, task=i)
            for i in range(10)]
    a, b = tmp_path / "first", tmp_path / "second"
    for path, group in ((a, jobs[:3]), (b, jobs[3:])):
        path.mkdir()
        config = dict(mode="stream", weights="qwen", code="abcdef", size=448, max_plans=2,
                      jobs=group, device="5")
        (path / "schedule.json").write_text(json.dumps(config))
    data = object_coverage(a, b)
    assert data["missing"] == data["scheduled"] == 10
    assert data["success_rate"] is None
    assert all(t["success"] is None for t in data["tasks"])
    config["jobs"] = jobs[2:]
    (b / "schedule.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="repeated"):
        object_coverage(a, b)
