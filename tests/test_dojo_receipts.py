"""Synthetic sensor and actuator unit tests. No simulator or checkpoint required."""
import json
from unittest.mock import Mock, patch

import numpy as np
import pytest

from airdive import run
from airdive.api import Arm, Camera, Observation, Target
from airdive.planner import Plan
from scripts import dojo_audit, dojo_buttons, dojo_receipts as rc

SOURCE = (20, 100, 760, 900)
TARGET = (800, 210, 980, 340)
LIFT = Plan("lift", SOURCE, SOURCE)
PICK = Plan("pick", SOURCE, TARGET)


class Table:
    """Exact target following, adjustable grip and synthetic native terminal bit."""
    def __init__(self, *, gap=.30, limit=120, stopped=None, win=False, blocked=False, home=0):
        rgb = np.full((120, 180, 3), 130, np.uint8)
        depth = np.ones((120, 180), np.float32)
        depth[49:72, 56:125] = .967
        rgb[49:72, 56:125, 0] = 230
        k = np.array([[510., 0., 90.], [0., 510., 60.], [0., 0., 1.]])
        pose = np.diag([1., -1., -1., 1.])
        pose[2, 3] = 1.70
        self.hands = {side: Arm(np.array([x, 0., .86]), 1.) for side, x in
                      (("left", -.3), ("right", .29))}
        self.obs = Observation("Pick up the item.", Camera(rgb, depth, k, pose), self.hands, .7)
        self.gap, self.max_steps, self.stopped, self.blocked = gap, limit, stopped, blocked
        self.win, self.steps, self.home_steps, self.home_limit = win, 0, 0, home
        self.calls = []

    def reset(self):
        return self.obs

    def observe(self):
        self.calls.append("observe")
        assert "result" not in self.calls
        return self.obs

    def step(self, target):
        assert "result" not in self.calls and "home" not in self.calls
        self.calls.append("step")
        self.steps += 1
        if not self.blocked:
            self.hands[target.arm] = Arm(target.xyz.copy(), max(target.opening, self.gap))
        return self.steps == self.stopped or self.steps >= self.max_steps

    def proprio(self):
        return self.hands

    def home(self):
        self.calls.append("home")
        self.home_steps = min(self.max_steps - self.steps, self.home_limit)
        self.steps += self.home_steps
        return self.steps == self.max_steps

    def result(self):
        self.calls.append("result")
        return dict(success=self.win, score=100. if self.win else 0., protocol="robodojo_rgbd",
                    layout_id=0, ik_misses=0, home_steps=self.home_steps, home_reached=False)

    def close(self):
        self.calls.append("close")


def policy(plan=LIFT):
    planner = Mock(info={"ready": True, "model": "local"})

    def predict(rgb, instruction, history, trace, source_ready=None):
        assert source_ready is None
        trace.text = json.dumps([plan.action, plan.source, plan.destination]) if isinstance(plan, Plan) else "?"
        trace.model = "synthetic"
        trace.total_ms = 1.
        return plan

    planner.predict.side_effect = predict
    return planner


def execute(env, plan=LIFT, turns=4):
    p = policy(plan)
    r = rc.measured(env, env.obs, p, "serial", turns)
    assert env.calls.count("result") == 1 and env.calls[-1] == "result"
    assert len(r["native_steps"]) == sum(x["steps"] for x in r["moves"])
    assert len(r["native_steps"]) == sum(x["steps"] for x in r["receipts"])
    assert r["steps"] == len(r["native_steps"]) + env.home_steps <= env.max_steps
    assert [x["sequence"] for x in r["native_steps"]] == list(range(1, len(r["native_steps"]) + 1))
    assert len(r["plans"]) == len(r["receipts"]) <= turns
    json.dumps(r, allow_nan=False)
    return r, p


def test_one_native_target_per_sequence():
    t = Table(limit=2)
    x = rc.NativeClock(t, t.hands)
    goal = Target("left", np.array([-.2, 0., .83]), .3)
    with pytest.raises(ValueError):
        x.submit(1, [goal, goal])
    r = x.submit(1, goal)
    assert r["sequence"] == 1 and r["error_m"] == 0 and r["aperture"] == .3
    for duplicate in (1, 3, True):
        with pytest.raises(ValueError):
            x.submit(duplicate, goal)
    assert t.steps == 1
    assert x.submit(2, goal)["at_limit"]
    with pytest.raises(RuntimeError):
        x.submit(3, goal)


def test_interrupted_step_never_reissued():
    t = Table()
    x = rc.NativeClock(t, t.hands)
    goal = Target("left", np.array([-.2, 0., .83]), .3)
    original = t.step

    def interrupt(q):
        original(q)
        raise RuntimeError("native fault")

    t.step = interrupt
    with pytest.raises(RuntimeError, match="native fault"):
        x.submit(1, goal)
    with pytest.raises(RuntimeError, match="closed"):
        x.submit(2, goal)
    assert t.steps == 1 and "result" not in t.calls


@pytest.mark.parametrize("plan", [LIFT, PICK])
def test_low_gap_requires_one_fresh_distinct_contact(plan):
    t = Table(gap=.01)
    result, p = execute(t, plan)
    assert result["outcome"] == "empty_grasp"
    assert [r["reason"] for r in result["receipts"]] == ["initial", "new_pinch"]
    assert all(r["lift_aperture"] == .01 for r in result["receipts"])
    assert t.calls.count("observe") == 1 and p.predict.call_count == 2
    before = result["receipts"][0]["steps"]
    assert t.calls[before] == "observe"
    assert p.predict.call_args_list[1].args[2][0].endswith("failed: empty_grasp")
    assert any(x.get("retry_shift_m", 0) >= .008 for x in result["feedback"])
    assert not any(m["phase"] == "transport" for m in result["moves"])


def test_unchanged_or_half_turn_contact_cannot_move_again():
    def unchanged(obs, src, old):
        return rc.dojo_retry.Contact(old.xyz.copy(), old.top, old.yaw + np.pi, old.span)
    with patch.object(rc.dojo_retry, "second_contact", unchanged):
        r, _ = execute(Table(gap=0))
    assert r["receipts"][1]["steps"] == 0 and r["receipts"][1]["status"] == "refused"
    assert "distinct" in r["plans"][1]["rejected"]
    assert r["outcome"] == "empty_grasp"


def test_high_aperture_is_uncertain():
    r, p = execute(Table(gap=1.), PICK)
    assert r["outcome"] == "grasp_unconfirmed" and p.predict.call_count == 1


def test_blocked_stops_without_repeating():
    r, p = execute(Table(blocked=True))
    assert r["outcome"] == "blocked" and p.predict.call_count == 1
    assert r["receipts"][0]["residual_m"] > .045
    assert r["first_motion_ms"] is None and not r["result"]["success"]


@pytest.mark.parametrize("success", [False, True])
def test_end_flag_and_limit_never_decide_success(success):
    t = Table(limit=2, win=success)
    r, _ = execute(t)
    assert r["receipts"][0]["status"] == "budget_reached"
    assert r["outcome"] == ("native_success" if success else "budget_truncated")
    assert r["result"]["success"] is success and "home" not in t.calls


def test_early_end_is_not_success():
    t = Table(stopped=1)
    r, _ = execute(t)
    assert r["steps"] == 1 and "home" not in t.calls
    assert r["outcome"] == "executed_unconfirmed" and r["receipts"][0]["ended"]


@pytest.mark.parametrize("win", [False, True])
def test_receipts_match_existing_audit(win):
    t = Table(win=win, home=3)
    r, _ = execute(t, PICK)
    assert r["outcome"] == ("native_success" if win else "executed_unconfirmed")
    assert r["receipts"][0]["released"]
    assert r["first_motion_ms"] > 0
    audit = dojo_audit.validate(dict(r, job={"episode": 0}, reset_s=.3,
                                   end_to_end_s=.3 + r["seconds"]), t.max_steps)
    assert audit["home_steps"] == 3
    assert audit["status"] == ("success" if win else "failure")


def test_plan_budget_and_malformed_plans():
    t = Table(gap=0)
    r, p = execute(t, turns=1)
    assert p.predict.call_count == 1 and len(r["receipts"]) == 1
    for invalid in ([LIFT, PICK], Plan("pick", SOURCE, SOURCE), Plan("lift", (True, 0, 1, 1), TARGET)):
        r, _ = execute(Table(), invalid)
        assert r["outcome"] == "refused" and not r["native_steps"]
    for mode, count in [("stream", 2), ("serial", True), ("serial", 0), ("serial", 5)]:
        with pytest.raises(ValueError):
            rc.measured(t, t.obs, policy(), mode, count)


def test_repeated_press_sequence_is_not_a_single_press():
    b = dojo_buttons.Button(SOURCE, (0., 0., .73), "blue", count=2)
    with patch.object(dojo_buttons, "button_sequence", return_value=(b,)):
        r, p = execute(Table())
    assert r["outcome"] == "refused" and not r["native_steps"]
    p.predict.assert_not_called()


def test_next_object_rejects_repeated_source_and_destination():
    t = Table()
    t.obs.instruction = "Put both red and blue blocks in the tray."

    def observe():
        t.obs.camera.rgb[0, 0, 0] += 1
        return t.obs

    t.observe = observe
    r, _ = execute(t, PICK)
    assert [x["status"] for x in r["receipts"]] == ["executed", "refused"]
    assert r["receipts"][1]["steps"] == 0
    assert r["plans"][1]["rejected"] == "repeated proposal"


def test_real_runner_and_local_only_command(tmp_path):
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text(json.dumps(dict(suite="robodojo", task="unit", episode=0, seed=0))+"\n")
    output = tmp_path / "run"
    args = ["--jobs", str(jobs), "--weights", str(tmp_path), "--output", str(output)]
    t, p = Table(win=True), policy()
    default = run.rollout
    with patch.object(run, "FrozenQwen", return_value=p) as local, \
            patch.object(run, "Planner") as other, patch.object(rc.robodojo, "make", return_value=t):
        for bad in (["--endpoint", "forbidden"], ["--mode", "stream"], ["--max-plans", "5"]):
            with pytest.raises(SystemExit):
                rc.main(args+bad)
        assert not output.exists()
        rc.main(args+["--fail-fast"])
        with pytest.raises(FileExistsError):
            rc.main(args)
    assert run.rollout is default and t.calls[-2:] == ["result", "close"]
    local.assert_called_once()
    other.assert_not_called()
    assert json.loads((output/"schedule.json").read_text())["mode"] == "serial"
    record, = output.glob("????????????????.json")
    data = json.loads(record.read_text())
    assert data["outcome"] == "native_success"
    assert data["controller_sha"] == rc.fingerprint()
    assert dojo_audit.validate(data, t.max_steps)["status"] == "success"


def test_stale_observation_after_release_refuses_before_predicting():
    t = Table()
    t.obs.instruction = "Put both red and blue blocks in the tray."
    r, p = execute(t, PICK)
    assert p.predict.call_count == 1
    assert r["plans"][0]["observation_sha"] == r["plans"][1]["observation_sha"]
    assert r["plans"][1]["rejected"] == "repeated view after placement"


def test_retry_refuses_changed_source_before_actuation():
    t = Table(gap=0)
    p = policy()
    p.predict.side_effect = [PICK, Plan("pick", (92, 100, 760, 900), TARGET)]
    r = rc.measured(t, t.obs, p)
    assert r["plans"][1]["rejected"] == "retry changed the source"
    assert r["receipts"][1]["steps"] == 0


def test_failed_attempt_does_not_count_as_a_placement():
    t = Table(gap=.01)
    t.obs.instruction = "Put both green and blue blocks on the tray."
    seen = 0

    def observe():
        nonlocal seen
        seen += 1
        t.gap = .28
        t.obs.camera.rgb[0, 0, 0] += 1
        return t.obs

    t.observe = observe
    r, p = execute(t, PICK)
    assert seen == 2
    assert [x["reason"] for x in r["receipts"]] == ["initial", "new_pinch", "next_object"]
    assert r["receipts"][1]["released"]
    assert r["plans"][2]["rejected"] == "repeated proposal"
    assert sum(s.endswith(" released") for s in p.predict.call_args_list[2].args[2]) == 1


def test_invalid_feedback_does_not_create_a_score():
    t = Table()
    t.step = lambda _: False
    with pytest.raises(RuntimeError, match="readback"):
        rc.measured(t, t.obs, policy())
    assert "result" not in t.calls
