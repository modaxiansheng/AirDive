import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import airdive_lean
from airdive_lean.route import UnsupportedInstruction, run, select


COVER = ("Cover the blocks from left to right, remember their colors, "
         "then uncover them in the order: red, green, and blue.")
SWAP = ("Pick up the two T-shaped blocks, swap their positions, "
        "and place them back with the correct orientations.")
EXCHANGE = "Swap the two blocks using the empty mat, pressing the button after each move."
UNSEEN = "Sort the objects by category into the three baskets."


@pytest.fixture
def episode(monkeypatch):
    host = SimpleNamespace(run_cover=Mock(), run_swap=Mock(), run_exchange=Mock(), _run=Mock())
    monkeypatch.setattr(airdive_lean, "episode", host, raising=False)
    return host


@pytest.mark.parametrize("text", [
    UNSEEN, COVER.replace("green", "red"), COVER.replace("left to right", "right to left"),
    "Never " + SWAP, EXCHANGE.replace("each", "the final"), EXCHANGE + " Then stop.",
])
def test_unknown_or_changed_constraint(text):
    assert select(text) == "fallback"


@pytest.mark.parametrize("text, choice", [
    (COVER, "cover"), (SWAP, "swap"), (EXCHANGE, "exchange"),
    (COVER.replace("red, green, and blue", "green, blue, and red"), "cover"),
])
def test_select_one(episode, tmp_path, text, choice):
    adapter, initial, planner, fallback = object(), SimpleNamespace(instruction=text), Mock(), Mock()
    out = tmp_path / "run"
    result = run(adapter, initial, out, planner=planner, fallback=fallback)
    selected = getattr(episode, "run_" + choice)
    args = [adapter, initial] + ([planner] if choice == "cover" else [])
    selected.assert_called_once_with(*args, out / "episode")
    assert result is selected.return_value
    assert sum(f.call_count for f in vars(episode).values()) == 1
    assert json.loads((out / "route.json").read_text())["route"] == choice
    fallback.assert_not_called()


def test_missing_controller(episode, tmp_path):
    del episode.run_exchange
    for i, text in enumerate((UNSEEN, EXCHANGE)):
        out = tmp_path / str(i)
        with pytest.raises(UnsupportedInstruction):
            run(object(), SimpleNamespace(instruction=text), out)
        assert not json.loads((out / "route.json").read_text())["available"]
        assert not (out / "episode").exists()


def test_no_replay_after_failure(episode, tmp_path):
    episode.run_swap.side_effect = RuntimeError("action consumed")
    out = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="action consumed"):
        run(object(), SimpleNamespace(instruction=SWAP), out, fallback=Mock())
    episode._run.assert_not_called()
    with pytest.raises(FileExistsError):
        run(object(), SimpleNamespace(instruction=SWAP), out)
    episode.run_swap.assert_called_once()


def test_one_fallback_command(episode, tmp_path):
    initial, decide = SimpleNamespace(instruction=UNSEEN), Mock(return_value={"op": "stop"})
    run(object(), initial, tmp_path / "fallback", fallback=decide)
    _, _, _, factory, calls, seconds = episode._run.call_args.args
    assert (calls, seconds) == (112, 520.)
    policy = factory(lambda: initial, Mock())
    view = {"remaining_calls": calls}
    assert policy(view) == {"op": "stop"}
    decide.assert_called_once_with(UNSEEN, view)
    assert policy.reason
