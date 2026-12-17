"""Exercise the offline preflight audit with synthetic runner records."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from scripts import dojo_audit as audit, dojo_shards


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def fixture(root, count=6, shards=1):
    jobs = [dict(suite="robodojo", task=f"task_{i}", seed=0, episode=0) for i in range(count)]
    limits = {j["task"]: 200 for j in jobs}
    folder, runs = root / "inputs", root / "runs"
    with patch.object(dojo_shards, "inventory", return_value=(jobs, limits)):
        data = dojo_shards.generate(root, folder, shards, seeds=[0], per_task=1)
    batches = []
    for spec in data["shards"]:
        batch = [json.loads(line) for line in (folder / spec["file"]).read_text().splitlines()]
        out = runs / Path(spec["file"]).stem / "out"
        write(out / "schedule.json", dict(mode="stream", jobs=batch))
        write(out / "startup.json", dict(seconds=8, info=dict(ready=True, gpu="gpu", model="local")))
        batches.append([(out / (audit.uid(job) + ".json"), job) for job in batch])
    return folder / "manifest.json", runs, batches


def outcome(job, success=True, motion_ms=140):
    motion = None if motion_ms is None else dict(ms=motion_ms, arm="left", step=1,
                                                displacement_m=.002, origin=[0, 0, 0], xyz=[0, .002, 0])
    return dict(job=job, mode="stream", steps=2, budget=200,
                result=dict(protocol="robodojo_rgbd", layout_id=0, success=success,
                            score=100 if success else 25, ik_misses=0, home_steps=1),
                seconds=3, reset_s=4, end_to_end_s=7, first_motion_ms=motion_ms,
                motion=motion, measurement_sha=audit.MEASUREMENT, plans=[dict(total_ms=300)])


def test_full_preflight_cli(tmp_path, monkeypatch):
    path, runs, batches = fixture(tmp_path, 54, 8)
    for batch in batches:
        for i, (record, job) in enumerate(batch):
            write(record, outcome(job, motion_ms=400 if i == 0 else 100))
    output = tmp_path / "audit.json"
    monkeypatch.setattr(sys, "argv", ["dojo_audit", "--manifest", str(path), "--runs", str(runs),
                                     "--output", str(output)])
    audit.main()
    report = json.loads(output.read_text())
    summary = report["summary"]
    assert report["complete"] and report["configurations"] == len(report["records"]) == 54
    assert summary["scheduled"] == summary["valid"] == summary["successes"] == 54
    assert report["startup_s"]["n"] == 8 and report["startup_s"]["mean"] == 8
    assert summary["timing"]["cold"]["first_motion_ms"]["n"] == 8
    assert summary["timing"]["cold"]["first_motion_ms"]["p95"] == 400
    assert summary["timing"]["warm"]["first_motion_ms"]["n"] == 46
    assert summary["timing"]["warm"]["first_motion_ms"]["p95"] == 100
    assert summary["timing"]["warm"]["end_to_end_s"]["mean"] == 7


def test_diagnostics_keep_errors_out_of_native_outcomes(tmp_path):
    path, runs, (batch,) = fixture(tmp_path)
    for i, (record, job) in enumerate(batch):
        if i == 0:
            write(record, dict(job=job, mode="stream", error="obs = env.reset()\nFileNotFoundError: layout"))
        if i == 1:
            write(record, outcome(job))
        if i == 2:
            raw = outcome(job, False, None)
            raw["result"]["ik_misses"] = 1
            raw["plans"] = [dict(rejected="box", total_ms=10), dict(rejected="depth", total_ms=12)]
            write(record, raw)
        if i == 3:
            write(record, dict(job=job, mode="stream", error="RuntimeError: unavailable"))
        if i == 5:
            write(record, outcome(job))
    report = audit.audit(path, runs)
    summary = report["summary"]
    assert not report["complete"]
    assert summary["missing"] == summary["init_errors"] == summary["runtime_errors"] == 1
    assert summary["valid"] == 3 and summary["successes"] == 2 and summary["failures"] == 1
    assert summary["success_pct_valid"] == 66.6667 and summary["no_motion"] == 1
    assert summary["mean_score_valid"] == 75 and summary["plans"] == 4
    assert summary["rejected_plans"] == 2 and summary["episodes_with_rejection"] == 1
    assert summary["ik_misses"] == summary["episodes_with_ik_misses"] == 1
    assert summary["timing"]["warm"]["first_motion_ms"]["n"] == 0
    assert summary["timing"]["unknown"]["first_motion_ms"]["n"] == 1
    assert report["records"][0]["error_type"] == "FileNotFoundError"
    assert report["records"][2]["score"] == 25


def test_missing_and_failed_startup(tmp_path):
    path, runs, batches = fixture(tmp_path, 4, 2)
    (batches[0][0][0].parent / "startup.json").unlink()
    write(batches[1][0][0].parent / "startup.json", dict(error="unavailable"))
    report = audit.audit(path, runs)
    assert report["startup_states"] == {"missing": 1, "error": 1}
    assert report["summary"]["missing"] == 4 and report["summary"]["success_pct_valid"] is None


def test_zero_steps_with_rejected_plan_is_valid(tmp_path):
    path, runs, (batch,) = fixture(tmp_path, 1)
    record, job = batch[0]
    raw = outcome(job, False, None)
    raw.update(steps=0, plans=[dict(rejected="invalid")])
    raw["result"].update(home_steps=0, score=0)
    write(record, raw)
    report = audit.audit(path, runs)
    summary = report["summary"]
    assert report["complete"]
    assert summary["valid"] == summary["failures"] == summary["zero_steps"] == summary["no_motion"] == 1
    assert summary["timing"]["cold"]["first_motion_ms"]["p95"] is None


@pytest.mark.parametrize("mutation", ["uid", "extra", "wrong_shard", "schedule", "job", "checksum",
                                      "measurement", "native", "steps", "timing", "unexpected_shard"])
def test_tampering(tmp_path, mutation):
    path, runs, batches = fixture(tmp_path, 6, 2)
    record, job = batches[0][0]
    raw = outcome(job)
    write(record, raw)
    if mutation == "uid":
        data = json.loads(path.read_bytes())
        data["shards"][0]["uids"][0] = data["shards"][1]["uids"][0]
        write(path, data)
    if mutation == "extra":
        write(record.with_name("ffffffffffffffff.json"), raw)
    if mutation == "wrong_shard":
        write(batches[1][0][0].parent / record.name, raw)
    if mutation == "unexpected_shard":
        write(runs / "shard-999/out" / record.name, raw)
    if mutation == "schedule":
        write(record.parent / "schedule.json", dict(mode="stream", jobs=[job, job]))
    if mutation == "job":
        write(record, dict(raw, job=batches[1][0][1]))
    if mutation == "checksum":
        (path.parent / "shard-000.jsonl").write_bytes(b"{}\n")
    if mutation == "measurement":
        write(record, dict(raw, measurement_sha="stale"))
    if mutation == "native":
        write(record, dict(raw, result=dict(raw["result"], success=1)))
    if mutation == "steps":
        write(record, dict(raw, steps=0))
    if mutation == "timing":
        write(record, dict(raw, first_motion_ms=10))
    with pytest.raises(ValueError):
        audit.audit(path, runs)
