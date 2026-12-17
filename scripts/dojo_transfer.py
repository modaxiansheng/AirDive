"""Optional RGB-D pick-and-place controller with an aperture check after lift."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from airdive.geometry import Contact, destination
from airdive.planner import PlanningError
from scripts import dojo_adaptive, dojo_feedback, dojo_retry


def route(rest, start, end):
    """Balance the longer reach against total horizontal travel from rest."""
    if not rest or not np.isfinite([*start[:2], *end[:2]]).all():
        raise PlanningError("invalid reach geometry")

    def cost(arm):
        a = np.linalg.norm(rest[arm][:2] - start[:2])
        b = np.linalg.norm(rest[arm][:2] - end[:2])
        return max(a, b) + .20 * (a + b) + .03 * a

    return min(rest, key=cost)


class TransferServo(dojo_feedback.FeedbackServo):
    previous_miss = None

    def approach(self, obs, action, src):
        if (action != "pick" or self.env.block_plan or self.env.deposit is not None
                or self.env.align_plan is not None or self.env.buttons):
            return super().approach(obs, action, src)
        # Depth processing overlaps destination decoding. A prefix alone cannot
        # commit either arm to a path before we know where the carry will end.
        contact = dojo_adaptive.pinch(obs, src)
        if self.previous_miss is not None:
            if np.linalg.norm(contact.xyz[:2] - self.previous_miss.xyz[:2]) < .065:
                contact = dojo_retry.second_contact(obs, src, self.previous_miss)
        return contact

    def _retreat(self, arm, yaw, high):
        state = self.env.proprio()[arm]
        target = np.r_[state.xyz[:2], max(high, state.xyz[2])]
        self.move(arm, target, 1., yaw, "retract", tolerance=.011)
        self.move(arm, self.env.rest[arm], 1., 0., "clear", tolerance=.018)

    def finish(self, obs, plan, approach):
        if not isinstance(approach, Contact):
            return super().finish(obs, plan, approach)
        c = approach
        target = destination(obs, plan.destination)
        distance = np.linalg.norm(target[:2] - c.xyz[:2])
        if not .026 < distance <= .76:
            raise PlanningError("invalid transfer distance")
        rest = self.env.rest
        near = min(rest, key=lambda k: np.linalg.norm(rest[k][:2] - c.xyz[:2]))
        arm = route(rest, c.xyz, target)
        site = None
        if not self.env.relayed and distance > .30 and c.span < .068:
            site = dojo_feedback.relay_site(obs, rest, near, c.xyz[:2], target[:2])
            if site is not None:
                arm = near
        p, yaw = c.xyz, c.yaw
        clearance = p[2] - obs.table_z
        high = max(c.top + .055, obs.table_z + .125, target[2] + clearance + .038)
        if high > obs.table_z + .35:
            raise PlanningError("obstructed carry trajectory")
        self.env.events.append({"arm": arm, "source_nearest": near, "relay": site is not None})
        state = self.env.proprio()[arm]
        if state.xyz[2] < high - .035:
            self.move(arm, np.r_[state.xyz[:2], high], 1., yaw, "clear")
        self.move(arm, np.r_[p[:2], high], 1., yaw, "approach", tolerance=.012)
        self.move(arm, p, 1., yaw, "lower", tolerance=.0035)
        if self.done:
            return
        reached = self.env.proprio()[arm].xyz
        if np.linalg.norm(reached[:2] - p[:2]) > .018:
            self._retreat(arm, yaw, high)
            raise PlanningError("insufficient horizontal alignment")
        grip = p.copy()
        grip[2] += np.clip(reached[2] - p[2] - .004, 0., .014)
        self.move(arm, grip, 0., yaw, "grasp", dwell=10)
        self.move(arm, np.r_[p[:2], high], 0., yaw, "lift", tolerance=.006)
        if self.done:
            return
        aperture = float(self.env.proprio()[arm].opening)
        self.env.events.append({"aperture_after_lift": aperture})
        if not .058 < aperture < .98:
            self.previous_miss = c
            self._retreat(arm, yaw, high)
            raise PlanningError("unconfirmed grasp, reobserve before carrying")
        self.previous_miss = None
        xy = target[:2] if site is None else site
        self.move(arm, np.r_[xy, high], 0., yaw, "transport", tolerance=.006)
        if self.done:
            return
        if self.env.proprio()[arm].opening <= .058:
            self._retreat(arm, yaw, high)
            raise PlanningError("lost grip in transit")
        z = target[2] + clearance + .012 if site is None else p[2] + .005
        self.move(arm, np.r_[xy, z], 0., yaw, "place", tolerance=.004)
        phase = "release" if site is None else "handoff"
        self.move(arm, np.r_[xy, z], 1., yaw, phase, dwell=7)
        self.env.relayed = site is not None
        self._retreat(arm, yaw, high)


def main(argv=None):
    fingerprint = sha256(bytes.fromhex(dojo_feedback.controller_hash())
                         + Path(__file__).read_bytes()).hexdigest()
    with patch.multiple(dojo_feedback, FeedbackServo=TransferServo,
                        controller_hash=lambda: fingerprint):
        return dojo_feedback.main(argv)


if __name__ == "__main__":
    main()
