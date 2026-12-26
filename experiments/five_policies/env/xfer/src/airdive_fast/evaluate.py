"""Run short, source-directed motion during the frozen planner's first request."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from airdive.api import Target
from airdive_v2.servo import Tilt
from airdive_v3 import compound, evaluate as v3
from scripts import native_eval
from .source import Approach, propose


def fingerprint():
    sha = sha256(bytes.fromhex(native_eval.fingerprint()))
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        sha.update(b"airdive_fast/" + p.name.encode() + b"\0" + p.read_bytes())
    return sha.hexdigest()


def advance(servo, table, proposal, capture=None):
    """A prefix never consumes a complete waypoint or authorizes a grasp."""
    env = servo.env
    if not proposal or servo.done or env.steps >= env.max_steps:
        return False
    hand = env.proprio()["right"]
    if not proposal.eligible(table, hand.xyz):
        return False
    target = Target("right", proposal.xyz, 1., proposal.yaw)
    actuator = Tilt(env, proposal.pitch) if proposal.pitch else env
    entry = dict(phase="source approach", arm="right", origin_xyz=hand.xyz.tolist(),
                 xyz=proposal.xyz.tolist(), opening=1., yaw=float(proposal.yaw),
                 pitch=float(proposal.pitch), at_step=env.steps,
                 start_ms=1000*(perf_counter()-servo.start))
    servo.log.append(entry)
    # Three native ticks at most. Stop sooner on arrival or loss of clearance.
    for tick in range(min(3, env.max_steps-env.steps)):
        before = env.steps
        servo.done = actuator.step(target)
        if env.steps != before + 1:
            raise RuntimeError("Unexpected native step count")
        hand = env.proprio()["right"]
        error = float(np.linalg.norm(hand.xyz - target.xyz))
        if servo.done or error <= .008 or hand.xyz[2] < table+.125:
            break
        if tick == 0 and capture:
            capture()
    entry.update(steps=env.steps-entry["at_step"], error_m=error, actual=hand.xyz.tolist(),
                 aperture=float(hand.opening), end_ms=1000*(perf_counter()-servo.start))
    return True


def preposition(obs, servo, text, capture=None):
    """Keep existing high open moves. Only approach the source for pending tasks."""
    for name in ("bowls", "fixtures"):
        probe = v3.Preview(servo.env)
        try:
            v3.SKILLS[name].handle(obs, probe, text)
        except v3.Hover:
            arm, p, opening, yaw, phase = probe.args
            if opening == 1 and p[2] >= obs.table_z + .125:
                servo.move(*probe.args, **probe.kw)
                servo.pending = probe
                return name
            # Only the high staging location is reused. The original closed
            # approach and the push still require full dispatch.
            if arm == "right" and phase == "flank plate":
                goal = Approach(p, yaw, probe.kw.get("pitch", 0.))
                if advance(servo, obs.table_z, goal):
                    return name
            return None
    goal = propose(obs, text)
    if goal and capture and goal.pitch:
        # A tilted wrist can obscure the open door on the very first tick.
        capture()
        capture = None
    if advance(servo, obs.table_z, goal, capture if "book" not in text else None):
        return "compound"
    return None


@contextmanager
def early_view():
    """Capture the destination before the wrist blocks it, within policy time.

    Only the first matching call may reuse this frame. A changed camera,
    observation or environment always calls the real renderer.
    """
    render, original = compound.overhead, v3.preposition
    snapshot = None

    def prepare(obs, servo, text):
        def capture():
            nonlocal snapshot
            snapshot = (servo.env, obs, render(servo.env, obs))
        return preposition(obs, servo, text, capture)

    def consume(env, obs, **options):
        nonlocal snapshot
        item, snapshot = snapshot, None
        if item and item[0] is env and item[1] is obs and not options:
            return item[2]
        return render(env, obs, **options)

    try:
        v3.preposition, compound.overhead = prepare, consume
        yield
    finally:
        v3.preposition, compound.overhead = original, render


@contextmanager
def fast_policy():
    """Use the same event clock, simulator and skill dispatch as the prior run."""
    original = v3.episode

    def episode(job, planner, pace):
        with early_view():
            record = original(job, planner, pace)
        if record["moves"] and "origin_xyz" in record["moves"][0]:
            record["origin_xyz"] = record["moves"][0]["origin_xyz"]
        return record

    with native_eval.native_camera():
        try:
            v3.episode, v3.fingerprint = episode, fingerprint
            yield
        finally:
            v3.episode = original


if __name__ == "__main__":
    with fast_policy():
        v3.main()
