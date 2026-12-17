"""Development controller for staged manipulations from the head RGB-D view."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from airdive import control, qwen
from airdive.adapters import robodojo
from airdive.geometry import crop
from airdive.planner import Plan, PlanningError
from scripts import (dojo_adaptive, dojo_align, dojo_blocks, dojo_buttons,
                     dojo_eval, dojo_language, dojo_reach, dojo_retry, dojo_slot,
                     motion_eval)


def relay_site(obs, rest, arm, source, target):
    """Check for an empty surface in the overlap between two reach envelopes."""
    if len(rest) != 2:
        return None
    other = next(name for name in rest if name != arm)
    a, b = rest[arm][:2], rest[other][:2]
    span = float(np.linalg.norm(b - a))
    if span < .25:
        return None
    axis = (b - a) / span
    middle = (a + b) / 2
    if (source - middle) @ axis > -.14 * span or (target - middle) @ axis < .22 * span:
        return None
    cross = np.array([-axis[1], axis[0]])
    along = np.clip(((source + target) / 2 - middle) @ cross, -.09, .09)
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    z = cloud[..., 2] - obs.table_z
    for shift in (0., -.075, .075):
        xy = middle + .042 * axis + (along + shift) * cross
        if max(np.linalg.norm(xy - v) for v in (a, b)) > .63 * span:
            continue
        if min(np.linalg.norm(xy - v) for v in (source, target)) < .09:
            continue
        # The disk and its visible quadrants must contain a supported table.
        dx, dy = cloud[..., 0] - xy[0], cloud[..., 1] - xy[1]
        disk = valid & ((dx*dx + dy*dy) < .069**2)
        if np.count_nonzero(disk) < 100 or np.any(disk & (np.abs(z) > .006)):
            continue
        if all(np.sum(disk & (dx*i > .01) & (dy*j > .01)) > 7
               for i in (-1, 1) for j in (-1, 1)):
            return xy
    return None


class FeedbackView(dojo_adaptive.View):
    def __init__(self, env, obs, model):
        super().__init__(env, obs, model)
        self.buttons = ()
        self.align_plan = None
        self.deposit = None
        self.previous_lift = None
        self.relayed = False
        self.placements = 0
        self.events = []

    def predict(self, rgb, instruction, history, trace, source_ready=None):
        self.buttons = dojo_buttons.button_sequence(self.obs, history)
        self.align_plan = dojo_align.align_plan(self.obs, history)
        self.deposit = dojo_slot.slot_plan(self.obs, history)
        plan = dojo_blocks.stack_plan(self.obs, history, contextual=True)
        self.block_plan = plan is not None
        if self.buttons:
            trace.model = "rgbd-counts"
            box = self.buttons[0].box
            plan = Plan("press", box, box)
            self.events.append({"counts": [b.count for b in self.buttons]})
        elif self.align_plan is not None:
            trace.model = "rgbd-straightedge"
            plan = self.align_plan
        elif self.deposit is not None:
            trace.model = "rgbd-slot"
            plan = self.deposit
        elif plan is not None:
            trace.model = "rgbd-faces"
        else:
            if self.placements and dojo_language.ordered_stack(instruction):
                # Avoid applying a generic cavity drop to an existing partial tower.
                raise PlanningError("cannot verify the next support face")
            return self.model.predict(rgb, instruction, history, trace, source_ready)
        trace.text = json.dumps([plan.action, plan.source, plan.destination])
        trace.source_ms = trace.total_ms = 1000*(perf_counter() - trace.started)
        if source_ready:
            source_ready(plan.action, plan.source)
        return plan


class FeedbackServo(dojo_adaptive.Servo):
    def approach(self, obs, action, src):
        if action == "press" and self.env.buttons:
            return None
        if self.env.align_plan is not None:
            return dojo_align.approach(self, obs, self.env.align_plan)
        if self.env.deposit is not None:
            return dojo_slot.approach(self, obs, self.env.deposit)
        if action == "lift":
            return dojo_retry.approach(self, obs, src)
        return super().approach(obs, action, src)

    def _return_home(self):
        if not self.done and self.env.steps < self.env.max_steps:
            self.env.home()
        self.done = True

    def _relay(self, arm, contact, high, site):
        p, yaw = contact.xyz, contact.yaw
        self.move(arm, p, 1., yaw, "lower", tolerance=.0028)
        self.move(arm, p, 0., yaw, "grasp", dwell=10)
        self.move(arm, np.r_[p[:2], high], 0., yaw, "lift", tolerance=.005)
        if self.done:
            return
        if self.env.proprio()[arm].opening < .075:
            raise PlanningError("empty grasp before transfer")
        self.move(arm, np.r_[site, high], 0., yaw, "transfer", tolerance=.006)
        place = np.r_[site, p[2] + .004]
        self.move(arm, place, 0., yaw, "set_down", tolerance=.003)
        self.move(arm, place, 1., yaw, "handoff", dwell=7, tolerance=.004)
        self.move(arm, np.r_[site, high], 1., yaw, "retract")
        self.move(arm, self.env.rest[arm], 1., 0., "clear", tolerance=.018)
        self.env.relayed = True
        self.env.events.append({"staged_by": arm, "site": site.tolist()})

    def finish(self, obs, plan, approach):
        if self.env.buttons:
            dojo_buttons.execute_buttons(self, obs, self.env.buttons)
            self._return_home()
            return
        if self.env.align_plan is not None:
            dojo_align.finish(self, obs, plan, approach)
            self._return_home()
            return
        if self.env.deposit is not None:
            dojo_slot.finish(self, obs, plan, approach)
            self._return_home()
            return
        if plan.action == "lift":
            dojo_retry.lift(self, approach)
            return
        if self.env.block_plan and not self.env.relayed:
            arm, contact, high = approach
            dest = dojo_adaptive.pinch(obs, plan.destination, block=True)
            site = relay_site(obs, self.env.rest, arm, contact.xyz[:2], dest.xyz[:2])
            if site is not None:
                self._relay(arm, contact, high, site)
                return
        super().finish(obs, plan, approach)
        if self.env.block_plan:
            self.env.relayed = False
            self.env.placements += 1
            if self.env.placements >= 2:
                self._return_home()


def controller_hash():
    names = ("feedback", "adaptive", "blocks", "language", "vlm", "buttons",
             "align", "reach", "eval", "retry", "slot")
    return sha256(b"".join(Path(__file__).with_name(f"dojo_{n}.py").read_bytes()
                           for n in names)).hexdigest()


def measured(env, obs, planner, *args, **kwargs):
    tracked = motion_eval.Measured(env, obs.arms)
    view = FeedbackView(tracked, obs, planner)
    with patch.object(control, "Servo", FeedbackServo):
        data = control.rollout(view, obs, view, *args, **kwargs)
    data["motion"] = tracked.measurement
    data["first_motion_ms"] = tracked.measurement["ms"] if tracked.measurement else None
    data["feedback"] = view.events
    data["measurement_sha"] = sha256(Path(motion_eval.__file__).read_bytes()).hexdigest()
    data["controller_sha"] = controller_hash()
    return data


def main(argv=None):
    with (patch.object(robodojo, "RoboDojo", dojo_reach.RadialReach),
          patch.object(qwen, "roles", dojo_language.roles),
          patch.object(motion_eval, "rollout", measured)):
        return dojo_eval.main(argv)


if __name__ == "__main__":
    main()
