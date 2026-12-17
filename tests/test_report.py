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
                rows.append(dict(benchmark=name, group=group, backend="a800-bf16", steps="3",
                                 uid=sha256(f"{name}:{group}:{i}".encode()).hexdigest()[:16],
                                 policy_s="3", with_setup_s="4", mean_reward=".2" if continuous else "",
                                 success="" if continuous else str(int(i == 0)),
                                 first_motion_ms="" if i else "100"))
    return rows


def test_accounting(monkeypatch):
    monkeypatch.setattr(report, "SIZES", {
        "LIBERO-Base": {"base40": 40, "base-second": 40},
        "dm_control": {"dm-control": 3},
    })
    summaries = list(report.compute(examples()))
    base = summaries[0]
    assert base["episodes"] == 80 and base["successes"] == 2
    assert base["backend"] == "a800-bf16" and base["mean_reward"] == ""
    assert base["no_motion"] == 78 and base["first_motion_p95_ms"] == 100
    assert base["success_with_motion_100ms_n"] == 2
    assert summaries[-1]["success_pct"] == ""
    assert summaries[-1]["mean_reward"] == .2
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


@pytest.mark.parametrize("backend", [None, "", "mixed", "gpu"])
def test_requires_known_backend(backend):
    rows = examples()
    if backend is None:
        del rows[0]["backend"]
    else:
        rows[0]["backend"] = backend
    with pytest.raises(ValueError, match="backend"):
        report.render(rows)


@pytest.mark.parametrize("steps", [None, "", " ", "-1", "+1", "1.0", "2e3", " 1", 1, True])
def test_steps_must_be_unsigned_decimal_text(steps):
    rows = examples()
    if steps is None:
        del rows[0]["steps"]
    else:
        rows[0]["steps"] = steps
    with pytest.raises(ValueError, match="steps"):
        report.render(rows)


def test_zero_steps_require_absent_motion(monkeypatch):
    monkeypatch.setattr(report, "SIZES", {"RoboTwin 2.0": {"table32": 1}})
    rows = examples()
    rows[0].update(steps="0", success="0", first_motion_ms="")
    summary, = report.compute(rows)
    assert summary["episodes"] == summary["no_motion"] == 1
    assert summary["first_motion_p95_ms"] == ""
    rows[0]["first_motion_ms"] = "0"
    with pytest.raises(ValueError, match="zero steps"):
        report.render(rows)


def assert_mixed_timing_hidden(row):
    assert row["backend"] == "mixed"
    for field in ("first_motion_p50_ms", "first_motion_p95_ms", "successful_completion_mean_s",
                  "episode_mean_s", "with_setup_mean_s", "success_with_motion_100ms_n",
                  "success_with_motion_300ms_n", "success_with_motion_500ms_n"):
        assert row[field] == ""


def test_a800_sxm_and_pcie_have_separate_clocks(monkeypatch):
    monkeypatch.setattr(report, "SIZES", {"RoboTwin 2.0": {"table32": 1, "twin-a": 1}})
    rows = examples()
    rows[1].update(backend="a800-pcie-bf16", first_motion_ms="450",
                   policy_s="5", with_setup_s="7")
    overall, sxm, pcie, table, extra = report.compute(rows)
    assert_mixed_timing_hidden(overall)
    assert overall["successes"] == 2 and overall["success_pct"] == 100
    assert sxm["selection"] == "all/a800-bf16" and pcie["selection"] == "all/a800-pcie-bf16"
    assert sxm["backend"] == table["backend"] == "a800-bf16"
    assert pcie["backend"] == extra["backend"] == "a800-pcie-bf16"
    assert sxm["first_motion_p95_ms"] == 100 and pcie["first_motion_p95_ms"] == 450
    assert sxm["episode_mean_s"] == 3 and pcie["episode_mean_s"] == 5
    assert sxm["success_with_motion_100ms_n"] == 1 and pcie["success_with_motion_100ms_n"] == 0


def test_mixed_groups_keep_success_and_split_timing(monkeypatch):
    monkeypatch.setattr(report, "SIZES", {"test": {"first": 3, "second": 1}})
    rows = examples()
    rows[0].update(backend="cpu-gguf", first_motion_ms="500", policy_s="4")
    rows[1].update(backend="cpu-fp32", first_motion_ms="300", success="1")
    rows[2].update(backend="cpu-fp32")
    table = list(report.compute(rows))
    assert [r["selection"] for r in table] == [
        "all", "all/a800-bf16", "all/cpu-fp32", "all/cpu-gguf",
        "first", "first/cpu-fp32", "first/cpu-gguf", "second",
    ]
    overall, gpu, fp32, gguf, first, _, _, second = table
    for row in (overall, first):
        assert_mixed_timing_hidden(row)
        assert row["with_motion"] == row["successes"] == row["episodes"] - 1
        assert row["no_motion"] == 1
    assert overall["success_pct"] == 75 and first["success_pct"] == 66.667
    assert gpu["backend"] == second["backend"] == "a800-bf16"
    assert gpu["success_with_motion_100ms_n"] == 1
    assert fp32["backend"] == "cpu-fp32" and fp32["success_pct"] == 50
    assert fp32["first_motion_p95_ms"] == 300 and fp32["success_with_motion_300ms_n"] == 1
    assert gguf["backend"] == "cpu-gguf" and gguf["successful_completion_mean_s"] == 4
    assert gguf["success_with_motion_300ms_n"] == 0 and gguf["success_with_motion_500ms_n"] == 1
    assert report.render(rows) == report.render(rows[::-1])


def test_mixed_reward_is_mean_over_episodes(monkeypatch):
    monkeypatch.setattr(report, "SIZES", {"dm_control": {"single": 3}})
    rows = examples()
    rows[0].update(backend="cpu-gguf", mean_reward="1")
    rows[1].update(mean_reward="0")
    overall, gpu, cpu = report.compute(rows)
    assert overall["mean_reward"] == .4
    assert gpu["mean_reward"] == .1 and cpu["mean_reward"] == 1
    assert overall["episode_mean_s"] == "" and gpu["episode_mean_s"] == 3
    for row in (overall, gpu, cpu):
        assert row["successes"] == row["success_pct"] == row["success_with_motion_500ms_n"] == ""


def test_single_batch_rosters(monkeypatch):
    monkeypatch.setattr(report, "SIZES", {"LIBERO-PRO": {"pro80": 80},
                                          "RoboTwin 2.0": {"table32": 32}})
    table = list(report.compute(examples()))
    assert [(r["selection"], r["episodes"]) for r in table] == [("all", 80), ("all", 32)]


def test_published_summary():
    with (report.ROOT/"results/episodes.csv").open(newline="") as f:
        text = report.render(list(csv.DictReader(f)))
    assert text == (report.ROOT/"results/AirDive-results.csv").read_text()
