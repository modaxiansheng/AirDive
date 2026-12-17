"""Match each published trial ID to its actual evaluation inputs."""
from collections import Counter
import csv
import json
import os
from pathlib import Path

import pytest

from airdive_aloha.evaluate import JOBS as ALOHA
from airdive_dm.evaluate import TASKS as JACO
from scripts import eval as launcher, native_suite, report, robotwin_roster


def published(name, group):
    with (report.ROOT / "results/episodes.csv").open(newline="") as stream:
        return Counter(r["uid"] for r in csv.DictReader(stream)
                       if r["benchmark"] == name and r["group"] == group)


def check(name, group, jobs):
    ids = Counter(map(launcher.trial_id, jobs))
    assert len(ids) == report.SIZES[name][group]
    assert published(name, group) == ids


@pytest.mark.parametrize("name", ["LIBERO-Base", "LIBERO-PRO", "LIBERO-Plus", "LIBERO-90"])
def test_libero(name):
    for group in report.SIZES[name]:
        check(name, group, launcher.roster(launcher.BATCHES[group]))


def test_kitchen():
    groups = json.loads((launcher.CONFIG / "kitchen_target50.json").read_text())
    targets = {task for tasks in groups.values() for task in tasks}

    def jobs(tasks, seeds=(7,)):
        return [dict(task=task, split="target", seed=seed) for task in tasks for seed in seeds]

    if "RoboCasa365 Target50" in report.SIZES:
        for group, tasks in groups.items():
            check("RoboCasa365 Target50", group, jobs(tasks))
    check("RoboCasa365 extra", "other-atomic",
          jobs(set(launcher.kitchen_tasks("casa-transfer")) - targets))
    check("RoboCasa365 feedback", "feedback",
          jobs(["CloseBlenderLid", "CloseDrawer", "PickPlaceCounterToSink"], (7, 8, 9)))


def test_diagnostics():
    for task in ("Lift", "Stack"):
        check("robosuite", task, [j for j in native_suite.JOBS if j["task"] == task])
    check("Gym ALOHA", "aloha", ALOHA)
    check("dm_control", "dm-control", [dict(environment_name=t, seed=7) for t in JACO])


@pytest.mark.skipif(not os.getenv("ROBOTWIN_ROOT"), reason="Local task descriptions needed")
def test_robotwin(tmp_path):
    robotwin_roster.generate(Path(os.environ["ROBOTWIN_ROOT"]), tmp_path)
    for group in report.SIZES["RoboTwin 2.0"]:
        path = tmp_path / (launcher.BATCHES[group].roster + ".jsonl")
        check("RoboTwin 2.0", group, [json.loads(s) for s in path.read_text().splitlines()])

