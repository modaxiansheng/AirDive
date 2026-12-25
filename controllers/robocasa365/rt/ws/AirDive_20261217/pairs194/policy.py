"""Visible-language and RGB-D gate for a single replacement skill.

The simulator adapter owns termination and scoring. Decisions use the imperative,
a robot-anchored view, measured gripper pose, and one ordinary visual proposal.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from time import perf_counter

import numpy as np

from airdive.control import Servo
from airdive.planner import PlanningError, Stream, check_box
from scripts.fixture_live import geom
from selection import observe_rail, side_for


def capture(obs, viewpoint, render):
    """Identical passive capture in both development arms, before issuing any command."""
    side = side_for(obs.instruction)
    if side is None:
        return None, {"reason": "ordinary_instruction"}
    base, basis, point, direction, _, distance = viewpoint()
    view = (base, basis, point, direction, -11., distance)
    frame = render(view)

    def recapture(dz):
        shift = np.array([0., 0., dz])
        return render((base + shift, basis, point + shift, direction, -11., distance))

    choice, audit = observe_rail(frame, base, basis, obs.arms["right"].xyz, side, recapture)
    audit.update(side=side, reason=choice.reason, count=choice.count, box=list(choice.box))
    return choice, audit


def use_drawer(enabled, instruction):
    return bool(enabled and side_for(instruction) is not None)


def check_proposal(plan):
    # A press is the known incompatible downward primitive for a horizontal pull.
    # Other manipulations or a malformed reply provide no authority to close the hand.
    if plan.action not in ("press", "pull"):
        raise PlanningError("incompatible primary proposal")
    check_box(list(plan.source))
    if plan.action == "pull":
        check_box(list(plan.destination))
        if tuple(plan.destination) == tuple(plan.source):
            raise PlanningError("degenerate pull proposal")


def execute(servo, choice, pending, detail):
    """Reuse the frozen contact controller, with a bounded open-hand prefix."""
    # A prefix can run before the proposal returns. Always drain the decoder.
    problem = None
    if choice.rail is not None:
        try:
            geom.preapproach(servo, choice.rail)
            detail["preapproach"] = True
        except PlanningError as exc:
            problem = str(exc)
    try:
        plan = pending.result()
        detail["action"] = plan.action
        detail["source"] = list(plan.source)
        check_proposal(plan)
    except PlanningError as exc:
        detail["model_rejection"] = str(exc)
        if problem is None:
            problem = str(exc)
    if choice.rail is None:
        raise PlanningError("drawer view unresolved: " + choice.reason)
    if problem:
        raise PlanningError(problem)
    if not servo.done:
        geom.pull_drawer(servo, choice.rail, approached=True)


def control(env, obs, planner, choice, executor=ThreadPoolExecutor):
    """The same primary image and text go to the same decoder as in the generic path."""
    if choice is None or side_for(obs.instruction) is None:
        raise ValueError("drawer control requires a matching intent")
    servo = Servo(env, env.start, [])
    detail = {"at_step": 0, "instruction": obs.instruction, "preapproach": False}
    trace = Stream()
    failure = None
    with executor(max_workers=1) as pool:
        answer = pool.submit(planner.predict, obs.camera.rgb, obs.instruction, [], trace)
        try:
            execute(servo, choice, answer, detail)
        except PlanningError as exc:
            failure = detail["rejected"] = str(exc)
    detail.update(asdict(trace))
    detail["start_ms"] = 1000 * (detail.pop("started") - env.start)
    return dict(steps=env.steps, budget=env.max_steps, seconds=perf_counter()-env.start,
                first_move_ms=servo.log[0]["start_ms"] if servo.log else None,
                plans=[detail], moves=servo.log, route="observed_drawer", failure=failure,
                auxiliary_rgbd=True)
