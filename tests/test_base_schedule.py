"""Validate both schedules without importing a model, simulator or GPU runtime."""
import json
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import base_schedule as schedule


def test_manifests():
    plans = schedule.verify()
    assert [len(plans["base200", i].splitlines()) for i in range(7)] == [29]*4 + [28]*3
    assert [len(plans["base1800", i].splitlines()) for i in range(7)] == [258] + [257]*6
    sets = [{json.loads(line)["episode"] for k, batch in plans.items()
             if k[0] == label for line in batch.splitlines()} for label in ("base200", "base1800")]
    assert sets[0].isdisjoint(sets[1]) and sets[0] | sets[1] == set(range(50))


@pytest.mark.parametrize("mode", ["wait", "overlap"])
def test_dispatch_binding(mode, monkeypatch):
    from airdive_v2.planner import Planner
    from airdive_v3 import evaluate
    from scripts import libero_overlap

    entered = []
    def inspect():
        assert evaluate.episode.func is libero_overlap.episode
        assert evaluate.episode.keywords == dict(registry="transfer", dispatch=mode)
        assert evaluate.Planner is Planner
        entered.append(evaluate.fingerprint())

    path = schedule.HERE / "runner.py"
    monkeypatch.setattr(evaluate, "main", inspect)
    monkeypatch.setattr(sys, "argv", [str(path), mode, "--mesa", "--paced"])
    with patch.dict(sys.modules, {"libero_compat": SimpleNamespace(install=lambda: None)}):
        runpy.run_path(str(path), run_name="__main__")
    assert entered == [schedule.CODE_SHA[mode]]


def test_ranker_device_only():
    patch_env = schedule.environment("2")
    assert patch_env["CUDA_VISIBLE_DEVICES"] == ""
    assert patch_env["AIRDIVE_DEVICE"] == "2"
    assert patch_env["HF_HUB_OFFLINE"] == "1"
