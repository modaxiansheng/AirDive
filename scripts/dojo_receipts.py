"""Opt-in, local-only RoboDojo controller with synchronous action receipts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from airdive import control, qwen
from airdive.adapters import robodojo
from airdive.api import Target
from airdive.geometry import choose_arm
from airdive.planner import Plan, PlanningError, Stream, check_box
from scripts import (dojo_eval, dojo_feedback, dojo_language, dojo_reach,
                     dojo_retry, dojo_transfer, motion_eval)


class NativeClock(motion_eval.Measured):
    """One validated target consumes one native step, with synchronous encoder readback."""

    def __init__(self, env, arms):
        super().__init__(env, arms)
        self.log = []
        self.ended = False
        self.closed = False
        self.expected = env.steps + 1

    def submit(self, sequence, target):
        before = self.steps
        if self.closed or self.ended or before >= self.max_steps:
            raise RuntimeError("closed action channel")
        if type(sequence) is not int or sequence != self.expected or sequence != before + 1:
            raise ValueError("duplicate or out-of-order action")
        if (not isinstance(target, Target) or target.arm not in self.origin or
                np.shape(target.xyz) != (3,) or not 0 <= target.opening <= 1 or
                not np.isfinite([*target.xyz, target.opening, target.yaw]).all()):
            raise ValueError("invalid single target")
        # Poison the channel until the step and its feedback have both succeeded.
        self.closed = True
        start = perf_counter()
        ended = super().step(target)
        state = self.env.proprio()[target.arm]
        if (type(ended) is not bool or self.steps != sequence or self.steps > self.max_steps or
                np.shape(state.xyz) != (3,) or not np.isfinite(state.xyz).all() or
                not 0 <= state.opening <= 1):
            raise RuntimeError("invalid native step or encoder readback")
        receipt = dict(sequence=sequence, arm=target.arm, start_ms=1000*(start-self.start),
                       end_ms=1000*(perf_counter()-self.start), xyz=state.xyz.tolist(),
                       aperture=float(state.opening), error_m=float(np.linalg.norm(state.xyz-target.xyz)),
                       ended=ended, at_limit=self.steps == self.max_steps)
        self.log.append(receipt)
        self.expected += 1
        self.ended = ended
        self.closed = False
        return receipt

    def step(self, target):
        ack = self.submit(self.expected, target)
        return ack["ended"] or ack["at_limit"]


class ActionServo(dojo_transfer.TransferServo):
    def _return_home(self):
        # Defer the adapter's bounded open-and-return until all turns have stopped.
        self.done = True


class Refusal(PlanningError):
    pass


def validate_plan(plan, view):
    if (not isinstance(plan, Plan) or type(plan.action) is not str or
            plan.action not in ("pick", "lift", "press", "push", "pull")):
        raise Refusal("one supported plan required")
    for box in (plan.source, plan.destination):
        if not isinstance(box, (tuple, list)):
            raise Refusal("invalid box")
        check_box(list(box))
    if plan.action in ("pick", "push", "pull") and tuple(plan.source) == tuple(plan.destination):
        raise Refusal("two distinct locations required")
    if view.buttons and (len(view.buttons) != 1 or view.buttons[0].count != 1):
        raise Refusal("a button sequence requires more than one press")


def repeat(plan, old):
    """Ignore small changes in normalized box coordinates when checking a previous plan."""
    return (old.action == plan.action and
            all(max(abs(a-b) for a, b in zip(x, y)) <= 20 for x, y in
                ((old.source, plan.source), (old.destination, plan.destination))))


def alternative(servo, obs, plan, previous):
    """Accept one nearby, observably different pinch after an apparent miss."""
    if plan.action != previous.action or plan.action not in ("pick", "lift"):
        raise Refusal("retry changed the action")
    view = servo.env
    if view.block_plan or view.deposit is not None or view.align_plan is not None or view.buttons:
        raise Refusal("retry changed the skill")
    old = view.previous_lift if plan.action == "lift" else servo.previous_miss
    if old is None:
        raise Refusal("no previous contact")
    if max(abs(a-b) for a, b in zip(plan.source, previous.source)) > 20:
        raise Refusal("retry changed the source")
    if plan.action == "pick" and max(abs(a-b) for a, b in zip(plan.destination, previous.destination)) > 20:
        raise Refusal("retry changed the destination")
    c = dojo_retry.second_contact(obs, plan.source, old)
    shift = float(np.linalg.norm(c.xyz[:2] - old.xyz[:2]))
    angle = abs((c.yaw - old.yaw + np.pi/2) % np.pi - np.pi/2)
    if (not np.isfinite([*c.xyz, c.yaw, c.span, c.top]).all() or
            not .009 < c.span < .071 or abs(c.xyz[2]-old.xyz[2]) > .04 or
            shift > .065 or (shift < .008 and angle < np.deg2rad(15))):
        raise Refusal("no distinct supported pinch")
    view.events.append(dict(retry_shift_m=shift, retry_yaw_rad=float(angle)))
    if plan.action == "pick":
        return c
    arm = choose_arm(obs, c.xyz)
    high = max(c.top + .046, obs.table_z + .117)
    state = view.proprio()[arm]
    if state.xyz[2] < high - .035:
        servo.move(arm, np.r_[state.xyz[:2], high], 1., c.yaw, "clear")
    servo.move(arm, np.r_[c.xyz[:2], high], 1., c.yaw, "approach", tolerance=.013)
    view.previous_lift = c
    return arm, c, high


def classify(moves, view, error, at_limit):
    """Interpret observable evidence only. The controller never evaluates a reward."""
    lift = next((m for m in reversed(moves) if m["phase"] == "lift"), None)
    gap = lift["aperture"] if lift else None
    release = next((m for m in reversed(moves) if m["phase"] == "release"), None)
    transport = next((m for m in reversed(moves) if m["phase"] == "transport"), None)
    handoff = next((m for m in reversed(moves) if m["phase"] == "handoff"), None)
    released = bool(lift and release and .058 < gap < .98 and release["aperture"] >= .90)
    staged = bool(lift and handoff and .058 < gap < .98 and handoff["aperture"] >= .90)
    if at_limit:
        state = "budget_reached"
    elif not moves:
        state = "refused"
    elif error is not None and any(m["error_m"] > .045 for m in moves):
        state = "blocked"
    elif lift and view.deposit is None and gap <= .058:
        state = "empty_grasp"
    elif lift and gap >= .98:
        state = "grasp_unconfirmed"
    elif transport and view.deposit is None and transport["aperture"] <= .058:
        state = "grip_lost"
    elif error is not None:
        state = "blocked" if any(m["phase"] in ("lower", "insert") and
                                 m["error_m"] > .018 for m in moves) else "incomplete"
    else:
        state = "executed"
    return dict(status=state, lift_aperture=gap, released=released, staged=staged,
                last_phase=moves[-1]["phase"] if moves else None,
                residual_m=moves[-1]["error_m"] if moves else None)


def _next_turn(report, view, attempted, prior_retry, completed):
    """Only a supported retry or a distinct multi-part instruction can continue."""
    if report["status"] == "empty_grasp" and not prior_retry:
        if (not view.block_plan and view.deposit is None and attempted and
                attempted[-1].action in ("pick", "lift") and report["last_phase"] == "clear" and
                report["residual_m"] <= .018 and all(a.opening >= .90 for a in view.proprio().values())):
            return "new_pinch"
    if report["status"] == "executed":
        if view.relayed and report["staged"]:
            return "handoff"
        if report["released"]:
            text = view.obs.instruction
            if view.block_plan or dojo_language.roles(text, completed) != dojo_language.roles(text, completed-1):
                return "next_object"
    return None


def fingerprint():
    h = sha256(bytes.fromhex(dojo_feedback.controller_hash()))
    for path in (Path(__file__), Path(dojo_transfer.__file__), Path(control.__file__),
                 Path(qwen.__file__), Path(robodojo.__file__), Path(motion_eval.__file__)):
        h.update(path.read_bytes())
    return h.hexdigest()


def measured(env, obs, planner, mode="serial", max_plans=2, save_frame=None):
    if mode != "serial" or type(max_plans) is not int or not 1 <= max_plans <= 4:
        raise ValueError("expected serial execution with one to four plans")
    if env.steps != 0 or env.max_steps < 1:
        raise ValueError("expected a freshly reset episode")
    start = perf_counter()
    clock = NativeClock(env, obs.arms)
    view = dojo_feedback.FeedbackView(clock, obs, planner)
    moves, plans, history, attempted, reports = [], [], [], [], []
    servo = ActionServo(view, start, moves)
    reason = "initial"
    retried = False
    observed = set()
    instruction = obs.instruction
    for i in range(max_plans):
        if i:
            obs = view.observe()
        if save_frame:
            save_frame(i, obs)
        before, offset = clock.steps, len(moves)
        trace = Stream()
        image = sha256()
        for a in (obs.camera.rgb, obs.camera.depth, obs.camera.K, obs.camera.T):
            image.update(np.ascontiguousarray(a).tobytes())
        frame = image.hexdigest()
        detail = dict(at_step=before, instruction=obs.instruction, observation_sha=frame)
        error = None
        if reason == "new_pinch":
            retried = True
        try:
            if obs.instruction != instruction:
                raise Refusal("instruction changed")
            if frame in observed and reason != "new_pinch":
                raise Refusal("repeated view after placement")
            observed.add(frame)
            plan = view.predict(obs.camera.rgb, obs.instruction, history[:], trace)
            validate_plan(plan, view)
            detail.update(action=plan.action, source=list(plan.source), destination=list(plan.destination))
            if reason == "new_pinch":
                if any(repeat(plan, old) for old in attempted[:-1]):
                    raise Refusal("repeated previous object")
                prepared = alternative(servo, obs, plan, attempted[-1])
            else:
                if any(repeat(plan, old) for old in attempted):
                    raise Refusal("repeated proposal")
                prepared = servo.approach(obs, plan.action, plan.source)
            attempted.append(plan)
            if not servo.done:
                servo.finish(obs, plan, prepared)
        except PlanningError as exc:
            detail["rejected"] = error = str(exc)
        detail.update(asdict(trace))
        detail["start_ms"] = (detail.pop("started") - start) * 1000
        plans.append(detail)
        report = classify(moves[offset:], view, error, clock.steps == clock.max_steps)
        report.update(turn=i + 1, reason=reason, first_step=before + 1 if clock.steps > before else None,
                      steps=clock.steps-before, remaining=clock.max_steps-clock.steps,
                      ended=clock.ended, end_ms=1000*(perf_counter()-start))
        reports.append(report)
        entry = trace.text[:120]
        if report["status"] != "executed":
            entry += " failed: " + report["status"]
        elif report["released"]:
            entry += " released"
        history.append(entry)
        if servo.done or clock.ended or clock.steps >= clock.max_steps or i + 1 == max_plans:
            break
        completed = sum(h.endswith(" released") for h in history)
        reason = _next_turn(report, view, attempted, retried, completed)
        if reason is None:
            break

    clock.closed = True
    active = clock.steps
    if active and not clock.ended and active < clock.max_steps:
        env.home()
    if not active <= env.steps <= env.max_steps or active != len(clock.log):
        raise RuntimeError("action accounting mismatch")
    verdict = env.result()
    if type(verdict.get("success")) is not bool or verdict["home_steps"] != env.steps-active:
        raise RuntimeError("invalid native outcome")
    last = next((r for r in reversed(reports) if r["steps"]), reports[-1])
    if verdict["success"]:
        status = "native_success"
    elif env.steps == env.max_steps:
        status = "budget_truncated"
    elif last["status"] == "executed":
        status = "executed_unconfirmed"
    else:
        status = last["status"]
    return dict(result=verdict, steps=env.steps, budget=env.max_steps, seconds=perf_counter()-start,
                first_move_ms=moves[0]["start_ms"] if moves else None, plans=plans, moves=moves,
                motion=clock.measurement, first_motion_ms=clock.measurement["ms"] if clock.measurement else None,
                feedback=view.events, receipts=reports, native_steps=clock.log, outcome=status,
                measurement_sha=sha256(Path(motion_eval.__file__).read_bytes()).hexdigest(),
                controller_sha=fingerprint())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="New directory for this controller only")
    ap.add_argument("--weights", type=Path, required=True, help="Existing local Qwen3.5-4B checkpoint")
    ap.add_argument("--model-python")
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--mode", choices=["serial"], default="serial")
    ap.add_argument("--max-plans", type=int, choices=range(1, 5), default=2)
    ap.add_argument("--frames", action="store_true")
    ap.add_argument("--fail-fast", action="store_true")
    args = ap.parse_args(argv)
    if not args.weights.is_dir() or args.size < 56:
        ap.error("local checkpoint and valid image size required")
    jobs = [json.loads(s) for s in args.jobs.read_text().splitlines() if s.strip()]
    if not jobs or any(j.get("suite") != "robodojo" for j in jobs):
        ap.error("expected only RoboDojo jobs")
    command = ["--jobs", str(args.jobs), "--output", str(args.output), "--weights", str(args.weights),
               "--mode", "serial", "--max-plans", str(args.max_plans), "--size", str(args.size)]
    if args.model_python:
        command.extend(["--model-python", args.model_python])
    if args.frames:
        command.append("--frames")
    if args.fail_fast:
        command.append("--fail-fast")
    args.output.mkdir(parents=True, exist_ok=False)
    with (patch.object(robodojo, "RoboDojo", dojo_reach.RadialReach),
          patch.object(qwen, "roles", dojo_language.roles),
          patch.object(motion_eval, "rollout", measured)):
        return dojo_eval.main(command)


if __name__ == "__main__":
    main()
