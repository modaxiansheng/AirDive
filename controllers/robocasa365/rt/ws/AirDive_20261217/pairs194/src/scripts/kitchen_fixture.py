"""AirDive CPU pilot for buttons and accessible upper rack fronts.

Only the calibrated image, language, base frame and hand pose enter control.
Run with scripts.kitchen_surface arguments, one planning call per trial.
"""
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

import numpy as np

from airdive.control import Servo
from airdive.geometry import crop
from airdive.planner import PlanningError, Stream
from airdive_casa import adapter
from airdive_kitchen import sensor
from scripts import kitchen_surface as surface


def intent(text):
    text = " ".join(text.lower().split())
    if re.search(r"\b(press|tap|push)\b.*\bbutton\b", text):
        return "button", text
    upper = re.search(r"\b(top|upper)\b", text)
    inward = re.search(r"\b(in|inside|inward|inwards)\b", text)
    if ("rack" in text and "dishwasher" in text and upper and inward
            and re.search(r"\b(push|slide)\b", text) and not re.search(r"\b(out|pull)\b", text)):
        return "rack", "grab the front horizontal bar of the top dishwasher rack"
    return None


def frontal(env, obs, kind):
    """Aim a single robot-relative sensor at the working height of the hand or drawer."""
    base, basis, *_ = sensor.viewpoint(env, obs)
    if kind == "button":
        # The dominant horizontal surface can be the kitchen floor.
        point = base + .42*basis[:, 0]
        point[2] = obs.arms["right"].xyz[2]
        elevation, distance = -12., 1.26
    else:
        point = base + basis @ [.25, 0., -.27]
        elevation, distance = -24., 1.32
    view = base, basis, point, basis[:, 0], elevation, distance
    with patch.object(sensor, "viewpoint", return_value=view):
        return sensor.observe(env, obs, width=448, rows=448)


def rail(frame, base, basis, box):
    """Fit horizontal lips with visible free space in a forward RGB-D image."""
    world, valid = crop(frame, (0, 0, 1000, 1000))
    points = (world-base) @ basis
    x, y, z = points.transpose(2, 0, 1)
    allowed = valid & (x > -.22) & (x < .70) & (abs(y) < .72) & (z > -.72) & (z < -.04)
    if box is not None:
        rows, cols = x.shape
        left, top, right, bottom = np.asarray(box)*[cols, rows, cols, rows]/1000
        yy, xx = np.ogrid[:rows, :cols]
        allowed &= ((xx >= left-8) & (xx <= right+8) & (yy >= top-8) & (yy <= bottom+8))
    edge = np.zeros_like(valid)
    for k in (2, 5):
        edge[k:] |= valid[:-k] & (x[:-k] - x[k:] > .025)
        edge[:-k] |= valid[k:] & (x[k:] - x[:-k] > .025)
    front = points[allowed & edge]
    if len(front) < 35:
        raise PlanningError("no visible rack lip")
    cells, counts = np.unique(np.rint(front[:, [0, 2]]/.01), axis=0, return_counts=True)
    choices = []
    for index in counts.argsort()[::-1][:32]:
        depth, height = cells[index]*.01
        line = front[(abs(front[:, 0]-depth) < .012) & (abs(front[:, 2]-height) < .011)]
        if len(line) < 35:
            continue
        low, high = np.quantile(line[:, 1], [.03, .97])
        if not .16 < high-low < .75:
            continue
        occupied = np.histogram(line[:, 1], bins=16, range=(low, high))[0]
        if (occupied > 0).sum() < 12:
            continue
        # Contact inside the observed span, closer to the arm than the far corner.
        lateral = np.clip(0., low+.06, high-.06)
        if abs(line[:, 1] - lateral).min() > .018:
            continue
        xyz = np.array([np.median(line[:, 0]), lateral, np.median(line[:, 2])])
        choices.append(xyz)
    if not choices:
        raise PlanningError("no supported horizontal edge")
    # Select a protruding front among the upper rack rails.
    high = max(p[2] for p in choices)
    upper = [p for p in choices if high-p[2] < .13]
    return min(upper, key=lambda p: p[0] + .15*abs(p[1]))


def push(servo, base, basis, lip, detail):
    """Advance parallel to the rack travel while tracking hand progress."""
    yaw = float(np.arctan2(basis[1, 0], basis[0, 0]))
    detail["lip"] = lip.tolist()
    advances = detail["advances_m"] = []

    def move(offset, dz, phase, pitch, **kwargs):
        action = partial(surface.feedback.prior.tilted_action, axis=basis[:, 1], pitch=pitch)
        point = base + basis @ (lip + [offset, 0., dz])
        with patch.object(adapter, "action", action):
            servo.move("right", point, 0., yaw, phase, **kwargs)
        servo.log[-1]["pitch"] = pitch
        return np.asarray(servo.log[-1]["actual"])

    move(-.105, .105, "approach rail", .70, tolerance=.012, limit=55)
    if servo.done:
        return
    last = move(-.075, .0, "align rail", 1.12, tolerance=.006, limit=45)
    if servo.done:
        return
    relative = basis.T @ (last-base) - lip
    if np.linalg.norm(relative[1:]) > .016:
        raise PlanningError("hand missed the rack front")
    offset = relative[0]
    for _ in range(21):
        if servo.done or servo.env.steps + 45 >= servo.env.max_steps or lip[0]+offset > .62:
            break
        actual = move(offset+.026, .0, "slide rack", 1.12, dwell=4, tolerance=.006, limit=12)
        delta = float((actual-last) @ basis[:, 0])
        advances.append(delta)
        offset += delta
        last = actual
        if delta < .004 or servo.log[-1]["error_m"] > .018:
            break
    if not servo.done:
        move(offset-.075, .0, "withdraw", 1.12, tolerance=.012)


def rollout(env, obs, planner, mode, max_plans):
    servo = Servo(env, env.start, [])
    detail = dict(at_step=0, instruction=obs.instruction)
    failure = None
    trace = Stream()
    try:
        route = intent(obs.instruction)
        if route is None:
            raise PlanningError("unsupported fixture instruction")
        kind, query = route
        detail.update(operation=kind, query=query)
        frame, base, basis = frontal(env, obs, kind)
        detail["camera_ms"] = 1000*(perf_counter()-env.start)
        trace = Stream()
        try:
            proposal = planner.predict(frame.rgb, query, [], trace)
            box = proposal.source
        except PlanningError as exc:
            if kind != "rack":
                raise
            detail["grounding_error"] = str(exc)
            box = None
        detail["model_source"] = box
        if kind == "button":
            if proposal.action != "press":
                raise PlanningError("expected a button press")
            surface.press(servo, surface.button(frame, box), detail)
        else:
            push(servo, base, basis, rail(frame, base, basis, box), detail)
    except PlanningError as exc:
        failure = detail["rejected"] = str(exc)
    detail.update(asdict(trace))
    detail["start_ms"] = (detail.pop("started")-env.start)*1000
    return dict(result=env.result(), steps=env.steps, budget=env.max_steps,
                seconds=perf_counter()-env.start,
                first_move_ms=servo.log[0]["start_ms"] if servo.log else None,
                plans=[detail], moves=servo.log, failure=failure, auxiliary_rgbd="camera_ms" in detail)


_parent_hash = surface.fingerprint


def fingerprint():
    return sha256(bytes.fromhex(_parent_hash()) + Path(__file__).read_bytes()).hexdigest()


def main():
    with patch.object(surface, "rollout", rollout), patch.object(surface, "fingerprint", fingerprint):
        surface.main()


if __name__ == "__main__":
    main()
