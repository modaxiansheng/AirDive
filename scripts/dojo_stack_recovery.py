"""Opt-in RGB-D recovery for unordered three-block stacking.

Run `python -m scripts.dojo_stack_recovery` with the regular RoboDojo arguments.
Use `--no-local-handoff` to require a globally detected handoff face, or
`--no-memory` to use only the current frame and ordinary feedback.
"""

from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from airdive import control
from airdive.geometry import crop
from airdive.planner import Plan, PlanningError
from scripts import dojo_adaptive, dojo_blocks, dojo_feedback, motion_eval


def _overlap(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def requested(instruction):
    """Leave color, order and other language constraints to the existing controller."""
    return bool(re.fullmatch(r"(?:please )?stack (?:the )?(?:three|3) (?:cubes|blocks)"
                             r"(?: with different textures)?[.!]?", " ".join(instruction.lower().split())))


def faces(obs):
    """Find planar plateaus before merging object silhouettes. No privileged masks."""
    xyz, valid = crop(obs.camera, (0, 0, 1000, 1000))
    z = xyz[:, :, 2] - obs.table_z
    h, w = z.shape
    mask = valid & (z > .015) & (z < .146)
    layer = np.where(mask, z, 0).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    flat = mask & ((cv2.dilate(layer, kernel)-cv2.erode(layer, kernel)) < .0015)
    levels = np.rint(layer * 1000).astype(np.int32)
    counts = np.bincount(levels[flat], minlength=150)
    peaks = [i for i in range(16, 146) if counts[i] >= 16 and
             counts[i] >= max(16, 0.2*counts[i-2:i+3].max())]
    for level in peaks:
        slab = mask & (np.abs(z - level * .001) <= .0026)
        _, cc, props, _ = cv2.connectedComponentsWithStats(slab.astype(np.uint8))
        for i, (x, y, dx, dy, area) in enumerate(props[1:], 1):
            if area < 37 or min(dx, dy) < 5 or min(x, y, w-x-dx, h-y-dy) < 2:
                continue
            roi = np.s_[y:y+dy, x:x+dx]
            pts = xyz[roi][cc[roi] == i]
            height = float(np.median(pts[:, 2])-obs.table_z)
            if abs(height-level*.001) > .00050 or np.ptp(np.quantile(pts[:, 2], [.25, .75])) > .0014:
                continue
            cloud = pts[:, :2].astype('float32')
            (cx, cy), edge, yaw=cv2.minAreaRect(cloud)
            a, b = sorted(edge)
            if not (.014 <= a <= b <= .078 and b < 1.32*a):
                continue
            face_area = cv2.contourArea(cv2.convexHull(cloud))/(a*b)
            side = (a+b)/2
            if face_area < .84 or not (.83 < height/side < 2.58):
                continue
            camera = obs.camera
            pixel = camera.K @ (camera.T[:3, :3].T @ (np.array([cx, cy, height+obs.table_z])-camera.T[:3, 3]))
            if not np.all(np.isfinite(pixel)) or pixel[2] <= 0:
                continue
            u, v = pixel[:2]/pixel[2]
            rx, ry = max(u-x, x+dx-u)+.5, max(v-y, y+dy-v)+.5
            box = tuple(int(round(t*1000/d)) for t, d in zip((u-rx, v-ry, u+rx, v+ry), (w, h, w, h)))
            if min(box) < 0 or max(box) > 1000:
                continue
            yield dict(box=box, xy=[float(cx), float(cy)], height=height, side=side,
                       aspect=b/a, fill=face_area, yaw=math.radians((yaw+45)%90-45))


def consistent(group):
    """Check common pitch, height ratios and physical separation."""
    candidates = sorted(group, key=lambda b: b['height'])
    pitch = candidates[0]['height']
    expected = (1, 1, 1) if len(group) == 3 else (1, 2)
    if not all(abs(c['height']/pitch - ratio) < .085 and
               .80 <= c['side']/pitch <= 1.105 for c, ratio in zip(candidates, expected)):
        return False
    for a, b in combinations(candidates, 2):
        if _overlap(a['box'], b['box']) or math.dist(a['xy'], b['xy']) < pitch*1.20:
            return False
    return True


def proposal(obs, history, report):
    """Propose a transfer only when exactly one geometric group is consistent."""
    if not requested(obs.instruction):
        report['reason'] = 'instruction'
        return None
    items = list(faces(obs))
    report['faces'] = items
    if not 2 <= len(items) <= 30:
        report['reason'] = 'candidate_count'
        return None
    groups = [g for g in combinations(items, 3) if consistent(g)]
    if history and not groups:
        groups = [g for g in combinations(items, 2) if consistent(g)]
    if len(groups) != 1:
        report['reason'] = 'ambiguous' if groups else 'no_group'
        return None
    group = groups[0]
    if len(group) == 3:
        left, target, right = sorted(group, key=lambda c: sum(c['box'][::2]))
        source = min((left, right), key=lambda c: math.dist(c['xy'], target['xy']))
    else:
        source, target = sorted(group, key=lambda c: c['height'])
    report.update(reason='consensus', source=source, target=target, objects=len(group))
    return Plan('pick', source['box'], target['box'])


def anchor(report):
    """Keep one tower base and the untouched face from an unambiguous first transfer."""
    if report.get('objects') != 3 or report.get('reason') != 'consensus':
        return None
    pick, base = report['source'], report['target']
    other = [f for f in report['faces'] if f not in (pick, base)
             and consistent((pick, base, f))]
    if len(other) != 1:
        return None
    return base, other[0]


def refit(obs, face):
    """Use the old projection as a search window only. Verify contact on current depth."""
    try:
        xyz, valid = crop(obs.camera, face['box'])
    except PlanningError:
        return None
    z = xyz[:, :, 2] - obs.table_z
    pitch = face['height']
    if np.any(valid & (z > pitch*1.12)):
        return None
    top = valid & (np.abs(z - pitch) < .08*pitch)
    if top.sum() < max(37, .45*top.size):
        return None
    cloud = xyz[top, :2].astype('float32')
    center, dims, angle = cv2.minAreaRect(cloud)
    a, b = sorted(dims)
    if not .78*pitch < a <= b < 1.12*pitch or b > a*1.24:
        return None
    fill = cv2.contourArea(cv2.convexHull(cloud))/(a*b)
    if fill < .84 or math.dist(center, face['xy']) > .14*pitch:
        return None
    # Reproject the current hull instead of sending the remembered command.
    v, u = np.nonzero(top)
    h, w = obs.camera.depth.shape
    x0 = max(0, int(np.rint(face['box'][0]*w/1000)))
    y0 = max(0, int(np.rint(face['box'][1]*h/1000)))
    box = (int(np.rint(1000*(x0+u.min())/w)), int(np.rint(1000*(y0+v.min())/h)),
           int(np.rint(1000*(x0+u.max()+1)/w)), int(np.rint(1000*(y0+v.max()+1)/h)))
    if min(box) < 0 or max(box) > 1000:
        return None
    return dict(box=box, xy=list(center), height=float(np.median(z[top])), side=(a+b)/2,
                aspect=b/a, fill=fill, yaw=math.radians((angle+45)%90-45))


def landing_face(obs, site, pitch):
    """Locate a square at the handoff plane using calibrated metric depth."""
    camera = obs.camera
    site = np.asarray(site, dtype=float)
    if site.shape != (2,) or not np.all(np.isfinite(site)) or not .012 < pitch < .080:
        return None
    # Bound a region spanning both sides of the expected object plus pose error.
    points = np.array([
        [*list(site + pitch * np.array([x, y])), obs.table_z + pitch * z]
        for x in (-1, 1) for y in (-1, 1) for z in (.90, 1.10)
    ])
    rays = ((points-camera.T[:3, 3]) @ camera.T[:3, :3]) @ camera.K.T
    if not np.isfinite(rays).all() or np.any(rays[:, 2] <= 0):
        return None
    coords = rays[:, :2] / rays[:, 2:]
    a, b = np.floor(coords.min(axis=0)).astype(int)
    c, d = np.ceil(coords.max(axis=0)).astype(int)+1
    h, w = camera.depth.shape
    if min(a, b) < 0 or c > w or d > h or min(c-a, d-b) < 6:
        return None
    depth = camera.depth[b:d, a:c].astype(float)
    y, x = np.indices(depth.shape)
    pixels = np.stack((x+a, y+b, np.ones_like(x)), axis=-1)
    rays = pixels @ (camera.T[:3, :3] @ np.linalg.inv(camera.K)).T
    xyz = rays * depth[:, :, None] + camera.T[:3, 3]
    z = xyz[:, :, 2]-obs.table_z
    radius = np.linalg.norm(xyz[:, :, :2]-site, axis=-1)
    valid = (depth > 0) & np.isfinite(xyz).all(axis=-1)
    if np.any(valid & (radius < .88*pitch) & (z > 1.12*pitch)):
        return None
    slab = valid & (np.abs(z-pitch) < .08*pitch) & (radius < .86*pitch)
    if slab.sum() < 37:
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(slab.astype('uint8'))
    if count < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, 4]))
    if stats[i, 4] < max(37, .96*slab.sum()):
        return None
    top = labels == i
    pts = xyz[top, :2].astype('float32')
    center, dims, angle = cv2.minAreaRect(pts)
    short, long = sorted(dims)
    if not .78*pitch < short <= long < 1.12*pitch or long > 1.25*short:
        return None
    height = float(np.median(z[top]))
    area = cv2.contourArea(cv2.convexHull(pts))
    fill = area / (short*long)
    if (fill < .84 or math.dist(site, center) > .20*pitch or
            np.quantile(np.abs(z[top]-height), .90) > .06*pitch):
        return None
    v, u = np.nonzero(top)
    box = tuple(int(round(1000*t/n)) for t, n in
                ((a+min(u), w), (b+min(v), h), (a+max(u)+1, w), (b+max(v)+1, h)))
    return dict(box=box, xy=list(center), height=height, side=(short+long)/2,
                aspect=long/short, fill=fill, yaw=math.radians((angle+45)%90-45))


def resume_stack(obs, report, memory, site=None, *, local_handoff=True):
    """Only pursue an observed double layer and a unique compatible remaining face."""
    if memory is None or report.get('reason') not in ('candidate_count', 'no_group', 'ambiguous'):
        return None
    base, pending = memory
    pitch = base['height']

    def near(item, n, xy):
        return (abs(item['height']/pitch-n) < .085 and
                .80*pitch < item['side'] < 1.105*pitch and math.dist(item['xy'], xy) < .29*pitch)

    items = report['faces']
    support = [f for f in items if near(f, 2, base['xy'])]
    if len(support) != 1:
        return None
    target = support[0]
    if site is not None:
        options = [f for f in items if near(f, 1, site)]
        if len(options) > 1:
            return None
        if options:
            source = options[0]
        elif local_handoff:
            source = landing_face(obs, site, pitch)
            if source is None:
                return None
            report['local_handoff'] = True
        else:
            return None
        kind = 'verified_handoff'
    else:
        source = refit(obs, pending)
        if source is None:
            return None
        kind = 'verified_remaining'
    if not consistent((source, target)):
        return None
    report.update(previous=report['reason'], reason=kind, source=source, target=target, objects=2)
    return Plan('pick', source['box'], target['box'])


def contact_matches(obs, plan, report):
    """Reject inconsistent source or destination geometry before any approach."""
    for field, box in (("source", plan.source), ("target", plan.destination)):
        try:
            pinch = dojo_adaptive.pinch(obs, box, block=True)
        except PlanningError:
            report["reason"] = "contact_rejected"
            return False
        face = report[field]
        if (np.linalg.norm(pinch.xyz[:2] - face["xy"]) > .20 * face["side"] or
                abs(pinch.top - (face["height"] + obs.table_z)) > .004):
            report["reason"] = "inconsistent_contact"
            return False
    return True


class StackRecoveryView(dojo_feedback.FeedbackView):
    """One episode of feedback, with optional recovery after a verified placement."""

    def __init__(self, env, obs, model, *, memory=True, local_handoff=True):
        super().__init__(env, obs, model)
        self.memory = memory
        self.local_handoff = memory and local_handoff
        self.reference = None
        self.decisions = []

    def predict(self, rgb, instruction, history, trace, source_ready=None):
        self.buttons = ()
        self.align_plan = None
        self.block_plan = False
        report = dict(reason="unmodified", action=None, attempt=len(history))
        self.decisions.append(report)
        if requested(instruction):
            if dojo_blocks.stack_plan(self.obs, history, contextual=True) is not None:
                report["reason"] = "preserve_original"
            else:
                plan = proposal(self.obs, history, report)
                if plan is None and history and self.placements == 1 and self.reference is not None:
                    site = self.events[-1].get("site") if self.relayed and self.events else None
                    if not self.relayed or site is not None:
                        plan = resume_stack(self.obs, report, self.reference, site,
                                            local_handoff=self.local_handoff)
                if plan is not None and contact_matches(self.obs, plan, report):
                    if self.memory and not history:
                        self.reference = anchor(report)
                    self.block_plan = True
                    report["action"] = [plan.action, plan.source, plan.destination]
                    trace.model = "rgbd-consensus"
                    trace.text = json.dumps(report["action"])
                    trace.source_ms = trace.total_ms = 1000 * (perf_counter() - trace.started)
                    if source_ready:
                        source_ready(plan.action, plan.source)
                    return plan
        return super().predict(rgb, instruction, history, trace, source_ready)


def measured(env, obs, planner, *args, memory=True, local_handoff=True, **kwargs):
    """Use the standard motion clock and servo, retaining the routing ledger per rollout."""
    tracked = motion_eval.Measured(env, obs.arms)
    view = StackRecoveryView(tracked, obs, planner, memory=memory, local_handoff=local_handoff)
    with patch.object(control, "Servo", dojo_feedback.FeedbackServo):
        data = control.rollout(view, obs, view, *args, **kwargs)
    data["motion"] = tracked.measurement
    data["first_motion_ms"] = tracked.measurement["ms"] if tracked.measurement else None
    data["feedback"] = view.events
    data["measurement_sha"] = sha256(Path(motion_eval.__file__).read_bytes()).hexdigest()
    settings = dict(memory=view.memory, local_handoff=view.local_handoff)
    base = dojo_feedback.controller_hash()
    signature = base.encode() + Path(__file__).read_bytes() + json.dumps(settings, sort_keys=True).encode()
    data["controller_sha"] = sha256(signature).hexdigest()
    data["stack_recovery"] = dict(settings, feedback_sha=base, decisions=view.decisions)
    return data


def main(argv=None):
    """Forward all evaluator flags and activate recovery only for this invocation."""
    args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--no-memory", action="store_true",
                        help="Use single-frame consensus without a stored tower reference.")
    parser.add_argument("--no-local-handoff", action="store_true",
                        help="Require a globally detected source at the handoff site.")
    options, remaining = parser.parse_known_args(args)
    if "-h" in remaining or "--help" in remaining:
        parser.print_help()
    runner = partial(measured, memory=not options.no_memory,
                     local_handoff=not options.no_local_handoff)
    with patch.object(dojo_feedback, "measured", runner):
        return dojo_feedback.main(remaining)


if __name__ == "__main__":
    main()
