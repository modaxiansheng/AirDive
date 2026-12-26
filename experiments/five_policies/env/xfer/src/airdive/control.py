"""Stream a guarded pre-approach while decoding, then execute a verified primitive."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from queue import Queue
from time import perf_counter

import numpy as np

from .api import Target
from .geometry import choose_arm, contact, destination
from .planner import PlanningError, Stream


def _at(xy, height):
    return np.array([*xy[:2], height], dtype=float)


class Servo:
    def __init__(self, env, started, log):
        self.env = env
        self.start = started
        self.log = log
        self.done = False

    def move(self, arm, xyz, opening, yaw, phase, *, dwell=0, tolerance=.008, limit=36):
        if self.done:
            return
        if getattr(self.env, 'trajectory_actions', False):
            dwell, limit = min(dwell, 1), min(limit, 8)
        before = self.env.steps
        goal = Target(arm, np.asarray(xyz, dtype=float), float(opening), float(yaw))
        state = self.env.proprio()[arm]
        if (not np.isfinite([*xyz, yaw, opening]).all()
                or np.linalg.norm(state.xyz - xyz) > .95):
            raise PlanningError("rejected unreachable or non-finite waypoint")
        t0 = perf_counter()
        entry = dict(phase=phase, arm=arm, xyz=goal.xyz.tolist(), opening=opening, yaw=float(yaw),
                     at_step=before, start_ms=(t0-self.start)*1000)
        self.log.append(entry)
        for i in range(limit):
            if self.env.steps >= self.env.max_steps:
                self.done = True
                break
            last = self.env.steps
            self.done = self.env.step(goal)
            if not last < self.env.steps <= self.env.max_steps:
                raise RuntimeError("simulator violated its step budget")
            state = self.env.proprio()[arm]
            if self.done or (i + 1 >= dwell and np.linalg.norm(state.xyz - xyz) <= tolerance):
                break
        error = float(np.linalg.norm(state.xyz - xyz))
        entry.update(steps=self.env.steps-before, error_m=error, actual=state.xyz.tolist(),
                     aperture=float(state.opening), end_ms=(perf_counter()-self.start)*1000)
        if not self.done and error > .045:
            raise PlanningError(f"{phase} stalled, error {error:.3f} m")

    def approach(self, obs, action, src):
        c = contact(obs, src)
        if action == "press":
            c.yaw = 0.
        arm = choose_arm(obs, c.xyz)
        high = max(c.top+.095, obs.table_z+.17)
        state = self.env.proprio()[arm]
        if state.xyz[2] < high-.04:
            self.move(arm, _at(state.xyz, high), 1., c.yaw, "clear")
        self.move(arm, _at(c.xyz, high), 1., c.yaw, "approach")
        return arm, c, high

    def finish(self, obs, plan, approach):
        arm, c, high = approach
        act = plan.action
        p, yaw = c.xyz, c.yaw
        if self.done:
            return
        if act == "press":
            self.move(arm, _at(p, c.top+.035), 0., yaw, "prepare", dwell=4)
            self.move(arm, _at(p, max(obs.table_z+.008, c.top-.015)), 0., yaw, "press", dwell=5)
            self.move(arm, _at(p, high), 1., yaw, "retract")
            return
        dest = None if act == "lift" else destination(obs, plan.destination)
        if dest is not None and np.linalg.norm(dest[:2]-p[:2]) > .76:
            raise PlanningError("destination too far from source")
        if act == "push":
            direction = dest[:2] - p[:2]
            norm = np.linalg.norm(direction)
            if norm < .015:
                raise PlanningError("push direction ambiguous")
            offset = direction / norm * (max(.02, c.span/2) + .024)
            start = _at(p[:2]-offset, p[2])
            self.move(arm, _at(start, high), 0., yaw, "behind")
            self.move(arm, start, 0., yaw, "lower")
            self.move(arm, _at(dest[:2]-offset*.5, p[2]), 0., yaw, "push")
            self.move(arm, _at(dest, high), 1., yaw, "retract")
            return
        self.move(arm, p, 1., yaw, "lower", tolerance=.004)
        self.move(arm, p, 0., yaw, "grasp", dwell=9)
        if act == "pull":
            self.move(arm, _at(dest, p[2]), 0., yaw, "pull")
            release = _at(dest, p[2])
        else:
            lift_z = high if dest is None else max(high, dest[2]+.105, obs.table_z+.205)
            self.move(arm, _at(p, lift_z), 0., yaw, "lift")
            if dest is None or self.done:
                return
            self.move(arm, _at(dest, lift_z), 0., yaw, "transport")
            release = _at(dest, min(lift_z, dest[2]+max(.05, p[2]-obs.table_z+.018)))
        self.move(arm, release, 0., yaw, "place")
        self.move(arm, release, 1., yaw, "release", dwell=7)
        self.move(arm, _at(release, max(high, release[2]+.07)), 1., yaw, "retract")


def rollout(env, obs, planner, mode="stream", max_plans=4, save_frame=None):
    """The simulation always stays on the main thread. One outstanding plan at most."""
    start = perf_counter()
    moves, calls, history = [], [], []
    servo = Servo(env, start, moves)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(max_plans):
            if servo.done:
                break
            if i:
                obs = env.observe()
            if save_frame:
                save_frame(i, obs)
            trace = Stream()
            event = Queue()
            result = pool.submit(planner.predict, obs.camera.rgb, obs.instruction, history[:], trace,
                                 lambda *args: event.put(args))
            result.add_done_callback(lambda _: event.put(None))
            detail = dict(at_step=env.steps, instruction=obs.instruction)
            try:
                early = None
                if mode == "stream":
                    prefix = event.get()
                    if prefix and not (result.done() and result.exception()):
                        early = servo.approach(obs, *prefix)
                plan = result.result()
                if early is None:
                    early = servo.approach(obs, plan.action, plan.source)
                k = len(moves)
                servo.finish(obs, plan, early)
                held = any(m["phase"]=="lift" and m["aperture"] > .09 for m in moves[k:])
                released = any(m["phase"]=="release" for m in moves[k:])
                history.append(trace.text + (" released" if held and released else ""))
                detail["action"] = plan.action
            except PlanningError as exc:
                detail["rejected"] = str(exc)
                history.append(f"{trace.text[:120]} failed: {exc}")
            finally:
                # Drain before observing again. Invalid suffixes cannot trigger contact.
                other = result.exception()
                if other is not None and not isinstance(other, PlanningError):
                    raise other
                detail.update(asdict(trace))
                detail["start_ms"] = (detail.pop("started") - start) * 1000
                calls.append(detail)
    if not servo.done and hasattr(env, "home") and env.steps < env.max_steps:
        env.home()
    result = env.result()
    if type(result.get("success")) is not bool:
        raise RuntimeError("adapter did not return a boolean success")
    elapsed = perf_counter() - start
    return dict(result=result, steps=env.steps, budget=env.max_steps, seconds=elapsed,
                first_move_ms=moves[0]["start_ms"] if moves else None, plans=calls, moves=moves)
