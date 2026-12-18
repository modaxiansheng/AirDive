"""Synthetic X5 geometry and action-boundary tests. No simulator or weights."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from airdive import control
from airdive.adapters import robodojo
from airdive.api import Target
from scripts import dojo_carry as carry, dojo_feedback, motion_eval


POSE = np.array([-.1, 0., 0., 1., 0., 0., 0.])
BASE = np.array([-.2, .1, 0.])


def target(distance=.008):
    return Target("left", np.array([distance, 0., 0.]), 0., .4)


def options(phase, distance=.008, mode="nominal-first", base=BASE):
    return list(carry.candidates(POSE, .1, base, target(distance), phase=phase, mode=mode))


@pytest.mark.parametrize("distance", [.008, .009, .0090001, .02])
def test_transport_boundary(distance):
    nominal = options("transport", distance)
    near = options("transport", distance, "hold-near")
    assert len(nominal) == len(near) == 5
    assert nominal[0][1] == {}
    np.testing.assert_array_equal(nominal[0][0], robodojo._link_goal(POSE, .1, target(distance)))
    if distance <= .009:
        assert near[0][1]["turn_rad"] == 0.
        np.testing.assert_allclose(near[0][1]["centre"], target(distance).xyz, atol=1e-15)
        np.testing.assert_array_equal(near[1][0], nominal[0][0])
    else:
        np.testing.assert_array_equal([x[0] for x in near], [x[0] for x in nominal])


@pytest.mark.parametrize("phase", sorted(carry.PHASES))
def test_pose_bounds_and_order(phase):
    items = options(phase, .06)
    assert len(items) == 5
    assert (items[0][1] == {}) == (phase in ("clear", "transport"))
    if phase != "transport":
        assert items[int(phase == "clear")][1]["turn_rad"] == 0.
    for goal, info in items:
        pos, rot = robodojo._link(goal)
        centre = pos + rot.apply([.1, 0., 0.])
        assert rot.magnitude() <= .18 + 1e-12
        assert np.linalg.norm(centre) <= info.get("step_limit_m", .024) + 1e-12
        if info:
            np.testing.assert_allclose(centre, info["centre"], atol=1e-15)
    assert len(options(phase, base=target().xyz)) == (1 if phase == "transport" else 2)


def trial(misses, mode="nominal-first"):
    robot = SimpleNamespace(gripper_bias=.1, default_root_pos=BASE, gripper_scale=(0., 1.))
    outcomes = [{"status": "Fail"}] * misses + [{"status": "Success", "joint_value": np.ones(6)}]
    manager = SimpleNamespace(get_real_endpose=lambda _: [POSE], get_joint=lambda _: [np.zeros(6)],
                              get_end_effector_real_val=lambda _: [[.5]],
                              solve_ik=Mock(side_effect=outcomes))
    sim = carry.CarryReach("robodojo", "example", 0, root=".", carry_mode=mode)
    sim._robots, sim._grips = {"left": robot}, {"left": 1.}
    sim.max_steps = 20
    env = sim._env = SimpleNamespace(robot_manager=manager, end_flag=[False],
                                     take_action_cnt=[0], unstable_envs=[])
    env.take_action = Mock(side_effect=lambda _: env.take_action_cnt.__setitem__(0, sim.steps + 1))
    return sim


@pytest.mark.parametrize("misses", [0, 1, 4, 5])
def test_one_real_action_even_after_all_misses(misses):
    sim = trial(misses)
    assert not sim.step(target(), phase="transport")
    assert sim.steps == 1 and sim._ik_misses == int(misses == 5)
    assert len(sim.carry_ik[0]["candidates"]) == min(5, misses + 1)
    assert sim._env.robot_manager.solve_ik.call_count == min(5, misses + 1)
    sim._env.take_action.assert_called_once()
    action = sim._env.take_action.call_args.args[0]
    np.testing.assert_allclose(action["left_arm_joint_state"], 0. if misses == 5 else .16)
    assert action["left_ee_joint_state"] == [0.]


def test_default_and_unknown_phase_use_standard_adapter():
    for phase in (None, "approach", "other"):
        sim = trial(1)
        sim.step(target(), phase=phase)
        assert sim._env.robot_manager.solve_ik.call_count == 1
        assert sim._ik_misses == 1 and not sim.carry_ik[0]["eligible"]


def test_reject_invalid_queries_before_advancing():
    sim = trial(0)
    with pytest.raises(ValueError):
        sim.step(target(np.nan), phase="place")
    sim._env.robot_manager.solve_ik.side_effect = [dict(status="Success", joint_value=[np.nan]*6)]
    with pytest.raises(ValueError), sim.carry_phase("place"):
        sim.step(target())
    assert sim.phase is None
    sim.steps = sim.max_steps
    with pytest.raises(RuntimeError):
        sim.step(target(), phase="place")
    sim._env.take_action.assert_not_called()
    with pytest.raises(ValueError):
        options("transport", mode="other")


def test_cli_wires_phase_through_measured_feedback():
    original = robodojo.make

    def fake_episode(view, obs, planner):
        servo = control.Servo(view, 0., [])
        servo.move("left", target().xyz, 0., 0., "transport", tolerance=.01)
        assert view.phase is None
        return {}

    def fake_run(args):
        assert args == ["--max-plans", "2"]
        sim = robodojo.make(suite="robodojo", task="example", seed=0, root=".")
        assert isinstance(sim, carry.CarryReach)
        fixture = trial(0)
        sim._robots, sim._grips, sim._env = fixture._robots, fixture._grips, fixture._env
        sim.max_steps = 20
        return motion_eval.rollout(sim, SimpleNamespace(arms=sim.proprio()), None)

    with (patch.object(dojo_feedback.dojo_eval, "main", fake_run),
          patch.object(control, "rollout", fake_episode)):
        a, b = [carry.main(["--carry-mode", mode, "--max-plans", "2"]) for mode in carry.MODES]
    assert robodojo.make is original
    assert a["controller_sha"] != b["controller_sha"]
    assert "turn_rad" not in a["carry_ik"][0]["candidates"][0]
    assert b["carry_ik"][0]["candidates"][0]["turn_rad"] == 0.
    assert b["motion"] is None


def test_single_help_has_mode_and_generic_arguments(capsys):
    with pytest.raises(SystemExit) as stop:
        carry.main(["--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    assert text.count("usage:") == 1
    assert "--output" in text and "--carry-mode" in text and "nominal-first" in text


def test_carry_resume_guard_checks_existing_trials_before_skip(tmp_path):
    import json
    runner = motion_eval.run
    write = runner.write
    job = {"suite": "robodojo", "task": "example", "seed": 2, "episode": 3}
    roster = tmp_path / "jobs.jsonl"
    roster.write_text(json.dumps(job) + "\n")
    output = tmp_path / "run"
    args = ["--jobs", str(roster), "--output", str(output)]
    trial = output / (runner.digest(job) + ".json")
    with patch.object(runner, "Planner") as planner, patch.object(
            runner, "one", side_effect=RuntimeError("test failure")) as one:
        planner.return_value.info = {}
        carry.main(args)
        marker = output / "carry.manifest"
        original = marker.read_bytes()
        identity = json.loads(original)
        record = json.loads(trial.read_text())
        assert record["carry_mode"] == identity["carry_mode"] == "nominal-first"
        assert record["controller_sha"] == identity["controller_sha"]
        assert "test failure" in record["error"]
        carry.main(args)
        with pytest.raises(ValueError, match="Incompatible carry record"):
            carry.main([*args, "--carry-mode", "hold-near"])
        trial.write_text(json.dumps({**record, "controller_sha": "wrong"}))
        with pytest.raises(ValueError, match="Incompatible carry record"):
            carry.main(args)
        trial.unlink()
        with pytest.raises(ValueError, match="Different carry mode"):
            carry.main([*args, "--carry-mode", "hold-near"])
        assert one.call_count == planner.call_count == 1
        assert marker.read_bytes() == original
    assert runner.write is write
