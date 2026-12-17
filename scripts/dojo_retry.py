"""Use gripper aperture and observed clearance to recover a failed lift."""
from __future__ import annotations

import numpy as np

from airdive.geometry import Contact, choose_arm
from airdive.planner import PlanningError
from scripts.dojo_adaptive import _surface, pinch


def second_contact(obs, box, previous):
    """Search other cross-sections of the reobserved object's top footprint."""
    base = pinch(obs, box)
    pts = _surface(obs, box)
    origin = np.median(pts[:, :2], axis=0)
    xy = pts[:, :2] - origin
    if len(pts) < 40 or np.linalg.norm(origin-previous.xyz[:2]) > .10:
        return base
    _, axes = np.linalg.eigh(np.cov(xy.T))
    proposals = []
    for normal in axes.T:
        along = np.array([-normal[1], normal[0]])
        u, v = xy @ normal, xy @ along
        lo, hi = np.quantile(v, [.04, .96])
        for fraction in (.5, .30, .70, .20, .80):
            mid = lo + (hi-lo) * fraction
            band = np.abs(v - mid) < .010
            if np.count_nonzero(band) < 14:
                continue
            bounds = np.quantile(u[band], [.03, .97])
            width = float(np.ptp(bounds))
            if not .009 < width < .071:
                continue
            centre = origin + normal * bounds.mean() + along * mid
            yaw = float(np.arctan2(normal[1], normal[0]) % np.pi - np.pi/2)
            height = float(np.quantile(pts[band, 2], .93)) - obs.table_z
            height = max(.009, height - min(.029, height*.56))
            # Prefer narrow, supported sections with clearance for both fingers.
            similarity = np.exp(-np.linalg.norm(centre - previous.xyz[:2]) / .02)
            same_axis = np.cos(yaw - previous.yaw) ** 2
            cost = width + .034*abs(fraction-.5) + .037*similarity*same_axis
            target = Contact(np.r_[centre, obs.table_z+height], base.top, yaw, width)
            proposals.append((cost, target))
    return min(proposals, key=lambda item:item[0])[1] if proposals else base


def approach(servo, obs, src):
    previous = servo.env.previous_lift
    contact = pinch(obs, src) if previous is None else second_contact(obs, src, previous)
    arm = choose_arm(obs, contact.xyz)
    high = max(contact.top+.046, obs.table_z+.117)
    state = servo.env.proprio()[arm]
    if state.xyz[2] < high-.035:
        servo.move(arm, np.r_[state.xyz[:2], high], 1., contact.yaw, "clear")
    servo.move(arm, np.r_[contact.xyz[:2], high], 1., contact.yaw, "approach", tolerance=.013)
    servo.env.previous_lift = contact
    return arm, contact, high


def lift(servo, approach_data):
    """Carry a retained object farther before retrying. Expose the table if empty."""
    arm, contact, high = approach_data
    p, yaw = contact.xyz, contact.yaw
    servo.move(arm, p, 1., yaw, "lower", tolerance=.0035, limit=29)
    if servo.done:
        return
    reached = servo.env.proprio()[arm].xyz
    if np.linalg.norm(reached[:2]-p[:2]) > .018:
        raise PlanningError("insufficient horizontal alignment")
    # Keep any modest excess height when the fingers encounter resistance.
    goal = p.copy()
    goal[2] += np.clip(reached[2] - p[2] - .004, 0., .014)
    servo.move(arm, goal, 0., yaw, "grasp", dwell=10, limit=14)
    first = np.r_[p[:2], p[2]+.141]
    servo.move(arm, first, 0., yaw, "lift")
    if servo.done:
        return
    state = servo.env.proprio()[arm]
    retained = .058 < state.opening < .98
    servo.env.events.append({"after_lift": float(state.opening), "held": bool(retained)})
    if retained:
        servo.move(arm, np.r_[p[:2], first[2]+.035], 0., yaw, "settle",
                   dwell=7, limit=12, tolerance=.009)
        if servo.done:
            return
        if servo.env.proprio()[arm].opening > .058:
            servo.move(arm, np.r_[p[:2], goal[2]+.014], 0., yaw, "set_down",
                       limit=17, tolerance=.006)
    if servo.done:
        return
    here = servo.env.proprio()[arm].xyz.copy()
    servo.move(arm, here, 1., yaw, "open", dwell=5, limit=7)
    servo.move(arm, np.r_[here[:2], max(here[2], high)], 1., yaw, "retract", limit=15)
    rest = servo.env.rest[arm]
    servo.move(arm, np.r_[rest[:2], max(rest[2], high)], 1., 0., "clear",
               limit=22, tolerance=.016)
