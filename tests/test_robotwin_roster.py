"""Test roster reconstruction without importing a simulator or loading a model."""
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from scripts import robotwin_roster as roster


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_partition_keeps_task_pairs_and_order(tmp_path, monkeypatch):
    remaining = [f"id_{i}" for i in range(34)]
    names = list(reversed(roster.TABLE)) + remaining
    source = tmp_path / "env_cfg/eval/all_tasks.yml"
    write(source, dict(tasks=names))
    monkeypatch.setattr(roster, "ORDER_SHA256", sha256("\n".join(names).encode()).hexdigest())
    groups = roster.groups(tmp_path)
    assert groups["table32.jsonl"] == roster.TABLE
    assert groups["twin_a34.jsonl"] == remaining[:17]
    assert groups["twin_b34.jsonl"] == remaining[17:]
    write(source, dict(tasks=names[::-1]))
    with pytest.raises(ValueError, match="order"):
        roster.groups(tmp_path)


def test_description_transform_and_seed_protocol(tmp_path):
    source = tmp_path / "description/task_instruction/id.json"
    write(source, dict(full_description=" <a> <b> "))
    payload = roster.encode_jobs(tmp_path, ["id"])
    rows = [json.loads(line) for line in payload.splitlines()]
    assert rows == [
        dict(suite="robotwin", task="id", seed=i, episode=i, config="demo_clean",
             expert_check=False, instruction=" a b ") for i in (0, 1)
    ]
    assert payload.endswith(b"\n") and b"\r" not in payload
    assert payload == b"".join((json.dumps(row, separators=(",", ":")) + "\n").encode()
                               for row in rows)


@pytest.mark.parametrize("data", [{}, {"full_description": 5}, {"full_description": "<> "}])
def test_missing_description(tmp_path, data):
    write(tmp_path / "description/task_instruction/id.json", data)
    with pytest.raises(ValueError, match="full_description"):
        roster.encode_jobs(tmp_path, ["id"])


def test_all_digests_checked_before_writing(tmp_path, monkeypatch):
    write(tmp_path / "description/task_instruction/id.json", dict(full_description="<a>"))
    payload = roster.encode_jobs(tmp_path, ["id"])
    valid = sha256(payload).hexdigest()
    monkeypatch.setattr(roster, "groups", lambda root: {"first": ["id"], "last": ["id"]})
    monkeypatch.setattr(roster, "FILE_SHA256", {"first": valid, "last": "0" * 64})
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="last"):
        roster.generate(tmp_path, output)
    assert not output.exists()
    monkeypatch.setitem(roster.FILE_SHA256, "last", valid)
    roster.generate(tmp_path, output)
    assert (output / "first").read_bytes() == (output / "last").read_bytes() == payload


@pytest.mark.skipif(not os.getenv("ROBOTWIN_ROOT"), reason="Requires a local RoboTwin checkout")
def test_local_rosters():
    root = Path(os.environ["ROBOTWIN_ROOT"]).expanduser()
    digests = {name: sha256(roster.encode_jobs(root, tasks)).hexdigest()
               for name, tasks in roster.groups(root).items()}
    assert digests == roster.FILE_SHA256
