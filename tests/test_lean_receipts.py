"""Consistency of the released small pilot. This test does not execute a simulator."""
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_distinct_pilot_layouts_and_controls():
    with (RESULTS / "lean-pilot.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    pairs = {}
    for row in rows:
        key = row["split"], int(row["seed"]), int(row["layout"])
        pairs.setdefault(key, []).append(row)
        assert row["task"] == "cover_blocks"
        assert row["success"] == "1" and float(row["score"]) == 100
        assert 0 < int(row["actions"]) < int(row["limit"])
        assert int(row["lifts"]) == 6 and int(row["post_place_checks"]) == 5
        assert row["terminal_call"] == "EpisodeFinished: cancelled"
    assert set(pairs) == {("development", 0, 0), ("pilot", 0, 24),
                          ("pilot", 1, 25), ("pilot", 2, 26)}
    for a, b in pairs.values():
        assert {a["model"], b["model"]} == {"gpt-6-astra", "Qwen3VL-4B-Instruct-Q4_K_M"}
        assert a["head_sha256"] != b["head_sha256"]
        for field in ("actions", "instruction_prompt_sha256", "schema_sha256",
                      "commands_sha256", "aperture_trace_sha256"):
            assert a[field] == b[field]
    with (RESULTS / "lean-geometry.csv").open() as stream:
        auto, joint = list(csv.DictReader(stream))
    for row in (auto, joint):
        assert row["model_calls"] == "0" and row["native_success"] == "1"
        assert row["seed"] == row["layout"] == "0"
    assert auto["commands_equal_to_astra"] == auto["aperture_equal_to_astra"] == "1"
    assert int(joint["actions"]) < int(auto["actions"])
