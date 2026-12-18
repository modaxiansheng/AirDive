"""CPU fixtures for concurrent skill checks and the original paced native clock."""
import json
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from airdive.api import Arm, Camera, Observation
from airdive.planner import PlanningError
from airdive_v3 import evaluate
from scripts import libero_overlap as overlap


TEXT = "Open the middle drawer"


def scene(text=TEXT):
    rgb = np.full((100, 100, 3), 135, np.uint8)
    depth = np.ones((100, 100))
    depth[40:62, 40:62] = .93
    K = np.array([[150., 0., 50.], [0., 150., 50.], [0., 0., 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = 1.8
    arm = Arm(np.array([-.15, .01, 1.0]), 1.)
    return Observation(text, Camera(rgb, depth, K, T), {"right": arm}, .8)


def skill(point=(0., 0., 1.), opening=1., phase="approach"):
    def handle(obs, servo, instruction):
        servo.move("right", np.array(point), opening, 0., phase)
        return True
    return SimpleNamespace(handle=handle)


def test_preview_needs_both_a_matched_instruction_and_metric_support(monkeypatch):
    env = SimpleNamespace(steps=0)
    obs = scene()
    monkeypatch.setattr(evaluate, "SKILLS", {"fixtures": skill()})
    assert overlap.assess(obs, env, TEXT)[0] == "fixtures"
    assert overlap.assess(obs, env, "Open the book.")[0] is None
    assert overlap.assess(obs, env, "Do not open the drawer.")[0] is None
    obs.camera.depth[:] = 1.
    assert overlap.assess(obs, env, TEXT)[0] is None
    obs.camera.depth[:] = np.nan
    assert overlap.assess(obs, env, TEXT)[0] is None
    assert env.steps == 0


@pytest.mark.parametrize("candidate", [
    skill(opening=0.), skill((.2, -.2, 1.)), skill((0., 0., .91)), skill((np.nan, 0., 1.)),
])
def test_bad_first_commands_cannot_bypass_ranking(monkeypatch, candidate):
    monkeypatch.setattr(evaluate, "SKILLS", {"fixtures": candidate})
    assert overlap.assess(scene(), SimpleNamespace(steps=0), TEXT)[0] is None


def test_unknown_probe_or_conflicting_skill_blocks_bypass(monkeypatch):
    def unknown(obs, servo, instruction):
        assert not hasattr(servo.env, "_env") and not hasattr(servo.env, "step")
        raise PlanningError("uncertain source")

    registry = {"fixtures": skill(), "compound": SimpleNamespace(handle=unknown)}
    monkeypatch.setattr(evaluate, "SKILLS", registry)
    direct, audit = overlap.assess(scene(), SimpleNamespace(steps=0), TEXT)
    assert direct is None and audit["uncertain"] == ["compound"]
    registry["compound"] = skill()
    direct, audit = overlap.assess(scene(), SimpleNamespace(steps=0), TEXT)
    assert direct is None and set(audit["candidates"]) == set(registry)


def test_missing_visual_target_for_one_clause_cannot_convert_to_partial_dispatch(monkeypatch):
    monkeypatch.setattr(evaluate, "SKILLS", {
        "fixtures": skill(), "groceries": SimpleNamespace(handle=lambda *_: False)})
    text = "open the middle drawer then put milk in the basket"
    direct, detail = overlap.assess(scene(text), SimpleNamespace(steps=0), text)
    assert direct is None and set(detail["language_candidates"]) == {"fixtures", "groceries"}


def test_only_one_extra_camera_capture_per_check_and_scope_is_restored(monkeypatch):
    main, captures = get_ident(), []
    env, obs = SimpleNamespace(steps=0), scene()
    original = overlap.compound.overhead

    def render(robot, frame):
        assert robot is env and get_ident() == main
        captures.append(frame)
        return frame

    def handle(frame, servo, text):
        assert overlap.compound.overhead(servo.env, frame) is frame
        assert overlap.view.overhead(servo.env, frame) is frame
        return skill().handle(frame, servo, text)

    monkeypatch.setattr(overlap.native_eval, "overhead", render)
    monkeypatch.setattr(evaluate, "SKILLS", {"fixtures": SimpleNamespace(handle=handle)})
    direct, detail = overlap.assess(obs, env, TEXT)
    assert direct == "fixtures" and detail["extra_view"] and len(captures) == 1
    assert overlap.compound.overhead is original


class Synthetic:
    def __init__(self, budget=10):
        self.obs = scene()
        self.steps, self.max_steps, self.neutral = 0, budget, 0
        self.started, self.response = Event(), Event()
        self.position = self.obs.arms["right"].xyz.copy()
        self._env = SimpleNamespace(step=self.native, get_sim_state=lambda: np.zeros(1))
        self._wrapped_images = self._success = self.closed = False

    def reset(self):
        return self.obs

    def proprio(self):
        return {"right": Arm(self.position, 1.)}

    def native(self, action):
        assert self.steps < self.max_steps
        assert self.started.wait(1)
        if np.array_equal(action, [0.]*6 + [-1.]):
            self.neutral += 1
        self.response.set()
        return dict(robot0_eef_pos=self.position, robot0_gripper_qpos=np.array([.04, .04])), 0, False, {}

    def step(self, target):
        self.position = target.xyz.copy()
        self._env.step(np.ones(7))
        self.steps += 1
        return self.steps >= self.max_steps

    def result(self):
        return dict(success=False)

    def close(self):
        self.response.set()
        self.closed = True


def run(monkeypatch, mode, registry, budget=10, delayed=False):
    main, env = get_ident(), Synthetic(budget)
    monkeypatch.setattr(overlap.libero, "make", lambda: env)
    monkeypatch.setattr(evaluate, "SKILLS", registry)
    monkeypatch.setattr(evaluate, "preposition", lambda *args: None)

    def predict(text):
        assert get_ident() != main and text == TEXT.lower()
        env.started.set()
        assert env.response.wait(1)
        if delayed:
            Event().wait(.04)
        return dict(route="compound", scores={"D": .8, "C": .2})

    record = overlap.episode({}, SimpleNamespace(predict=predict), True,
                             registry="transfer", dispatch=mode)
    assert env.closed and env.neutral == record["holds"]
    assert record["result"] == {"success": False}
    assert record["steps"] == env.steps == env.neutral + sum(m["steps"] for m in record["moves"])
    assert record["request_start_ms"] <= record["model_ready_ms"] <= 1000*record["policy_s"]
    assert record["policy_s"] <= record["full_s"]
    json.dumps(record, allow_nan=False)
    return record


def test_direct_rule_records_shadow_even_for_disagreement_and_includes_join(monkeypatch):
    row = run(monkeypatch, "overlap", {"fixtures": skill()}, delayed=True)
    assert row["decision"] == "unique_rgbd_rule" and row["holds"] == 0
    assert row["selected"] == "fixtures" and row["model"] is None
    assert row["model_ran"] and not row["model_used_for_dispatch"]
    assert row["shadow_model"]["route"] == "compound"
    assert row["first_command_ms"] <= row["first_motion_ms"] <= row["control_end_ms"]
    assert row["control_end_ms"] < row["model_ready_ms"]


@pytest.mark.parametrize("mode", ["wait", "overlap"])
def test_conflict_waits_on_neutral_physics_commands_and_uses_model(monkeypatch, mode):
    row = run(monkeypatch, mode, {"fixtures": skill(), "compound": skill()})
    assert row["decision"] == "ranked" and row["holds"] > 0
    assert row["model"]["route"] == row["selected"] == "compound"
    assert row["model_used_for_dispatch"] and row["shadow_model"] is None
    assert row["decision_ms"] >= row["model_ready_ms"]
    assert row["first_motion_ms"] >= row["holds"]*49.
    assert (row["probe"] is None) == (mode == "wait")


def test_budget_exhausted_while_waiting_does_not_dispatch(monkeypatch):
    row = run(monkeypatch, "wait", {"fixtures": skill()}, budget=1)
    assert row["holds"] == row["steps"] == row["budget"] == 1
    assert row["decision"] == "no_dispatch" and not row["model_used_for_dispatch"]
    assert row["first_motion_ms"] is None and not row["moves"]


def test_both_registry_contexts_restore_and_fingerprints_include_dispatch():
    before = evaluate.episode, evaluate.Planner, evaluate.fingerprint, evaluate.preposition
    tags = set()
    for name in ("steady", "transfer"):
        for dispatch in ("overlap", "wait"):
            with overlap.cpu_policy(name, dispatch):
                assert evaluate.Planner is overlap.cpu_transfer.CPUPlanner
                tags.add(evaluate.fingerprint())
            assert before == (evaluate.episode, evaluate.Planner, evaluate.fingerprint, evaluate.preposition)
    assert len(tags) == 4


def test_cli_rejects_missing_pacing_or_visible_cuda(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "1")
    opts = ["--registry", "transfer", "--dispatch", "overlap", "--mesa"]
    with pytest.raises(SystemExit):
        overlap.main(opts)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(SystemExit):
        overlap.main(opts + ["--paced"])


def test_ready_controller_preserves_budget_and_records_late_result(monkeypatch):
    from airdive_joint import libero_overlap as joint
    from airdive_joint.runner import policy, snapshot

    env = Synthetic(budget=1)
    monkeypatch.setattr(joint.libero, "make", lambda: env)
    monkeypatch.setattr(evaluate, "preposition", lambda *args: None)
    original = snapshot._episode

    def predict(text):
        assert text == TEXT.lower()
        env.started.set()
        assert env.response.wait(2)
        return dict(route="compound", scores={"D": .8, "C": .2})

    with policy("ready", dict(checkpoint={}, events=[])):
        with monkeypatch.context() as m:
            m.setattr(evaluate, "SKILLS", {"fixtures": skill(), "compound": skill()})
            row = snapshot._episode({}, SimpleNamespace(predict=predict), True,
                                    registry="transfer", dispatch="overlap")
    assert snapshot._episode is original
    assert row["steps"] == row["budget"] == 1
    assert row["holds"] == env.neutral == 0 and env.closed
    assert row["decision"] == "fixed_pending" and row["ready_only"]
    assert row["dispatch_order"] == ["fixtures", "compound"]
    assert row["selected"] == "fixtures" and row["attempted"] == ["fixtures"]
    assert not row["model_used_for_dispatch"] and row["model"] is None
    assert row["shadow_model"]["route"] == "compound"
    assert row["decision_ms"] < row["model_ready_ms"]
    assert row["control_end_ms"] + row["post_control_wait_ms"] == pytest.approx(1000*row["policy_s"])
    assert row["full_s"] >= row["policy_s"]


def test_ready_controller_keeps_completed_rankings_and_surfaces_errors():
    from concurrent.futures import Future
    from airdive_joint.libero_overlap import _choose_order

    done = Future()
    done.set_result((dict(scores={"C": .2, "D": .8}), 0., 2.))
    assert _choose_order(done, False) == (["compound", "fixtures"], True)
    assert _choose_order(done, True) == (["compound", "fixtures"], True)
    failed = Future()
    failed.set_exception(RuntimeError("ranker offline"))
    with pytest.raises(RuntimeError, match="ranker offline"):
        _choose_order(failed, False)


def test_ready_late_reply_cannot_reorder_skills(monkeypatch):
    from airdive_joint import libero_overlap as joint
    from concurrent.futures import Future

    decline = SimpleNamespace(handle=lambda *_: False)
    registry = {"fixtures": decline, "compound": decline}
    monkeypatch.setattr(evaluate, "SKILLS", registry)
    pending = Future()
    order, used = joint._choose_order(pending, False)
    assert not used and not pending.done()
    pending.set_result((dict(scores={"D": .9, "C": .1}), 0., 100.))
    assert order == list(registry)
