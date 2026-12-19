"""Offline checks of the published Base session order and the explicit run path."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from scripts import model_check, replay_sessions as replay

ROOT = Path(__file__).resolve().parents[1]


def test_full_schedule_matches_recorded_order_and_cold_starts():
    manifests = [replay.roster(s) for s in range(10)]
    assert sha256(b"".join(manifests)).hexdigest() == replay.ROSTER_SHA256
    with (ROOT / "results/base-replay.csv").open(newline="", encoding="utf-8") as stream:
        recorded = [r for r in csv.DictReader(stream) if r["condition"] == "reuse-ready"]
    assert len(recorded) == 2000
    ids = []
    for s, manifest in enumerate(manifests):
        jobs = [json.loads(line) for line in manifest.splitlines()]
        assert len(jobs) == 200
        for i, job in enumerate(jobs):
            row = recorded[200 * s + i]
            assert (int(row["session"]), int(row["position"]), int(row["cold"])) == (s, i, int(i == 0))
            assert job == dict(suite=row["suite"], task=int(row["task"]), episode=int(row["episode"]),
                               variant="base", seed=2026)
            key = sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
            assert key == row["uid"]
            ids.append(key)
    assert len(set(ids)) == 2000
    digest = sha256(("".join(uid + "\n" for uid in ids)).encode()).hexdigest()
    assert digest == "1bbba08428a41cdeabd7cb33b0d6fb8688dbaed5cea9eba05e6523f1342a3a06"


def test_export_needs_only_standard_library(tmp_path):
    target = tmp_path / "untouched"
    out = subprocess.check_output([sys.executable, "-BS", "-m", "scripts.replay_sessions",
                                   "--session", "9", "--output", str(target)], cwd=ROOT)
    assert out == replay.roster(9)
    assert not target.exists()


def test_invalid_session_and_changed_roster(monkeypatch):
    for value in (True, -1, 10, 1.5, "1"):
        with pytest.raises(ValueError):
            replay.roster(value)
    monkeypatch.setattr(replay, "SUITES", tuple(reversed(replay.SUITES)))
    with pytest.raises(ValueError, match="order"):
        replay.roster(0)


def test_run_requires_local_resources(tmp_path, monkeypatch, capsys):
    launch = Mock()
    monkeypatch.setattr(replay.joint_libero, "run", launch)
    monkeypatch.delenv("LIBERO_CONFIG_PATH", raising=False)
    weights = tmp_path / "Qwen3.5-4B"
    out = tmp_path / "fresh"
    base = ["--session", "7", "--run"]
    args = base + ["--python", sys.executable, "--weights", str(weights), "--output", str(out)]

    def denied(argv, reason):
        with pytest.raises(SystemExit) as exc:
            replay.main(argv)
        assert exc.value.code == 2
        assert reason in capsys.readouterr().err
        launch.assert_not_called()

    denied(base, "--device")
    denied(args + ["--device", "0,1"], "one assigned")
    args += ["--device", "0"]
    denied(args, "LIBERO_CONFIG_PATH")
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path))
    config = {field: str(tmp_path / field) for field in ("bddl_files", "init_states")}
    (tmp_path / "config.yaml").write_text(json.dumps(config))
    denied(args, "Missing local")
    for field in config.values():
        for suite in replay.SUITES:
            folder = Path(field) / suite
            folder.mkdir(parents=True)
            (folder / "example").write_text("fixture")
    denied(args, "checkpoint")
    check = Mock()
    monkeypatch.setattr(model_check, "check", check)
    replay.main(args)
    check.assert_called_once_with("ranker", weights)
    launch.assert_called_once()
    params, batch = launch.call_args.args
    assert (params.mode, params.stage, params.shard) == ("reuse-ready", "base-replay", 7)
    assert not params.paired and not params.hold_pairs
    assert params.device == "0" and params.output == out
    assert batch == replay.roster(7)
    launch.reset_mock()
    out.mkdir()
    denied(args, "fresh output")
