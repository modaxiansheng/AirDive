"""Optional RGB-D fallback for a regular column of rectangular grips.

The existing route runs first. No new view or query, no task IDs, no access
to simulator internals. The original preapproach and feedback pull execute
only after checking all candidates against the complete input point cloud.
"""
import hashlib
import math
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import column66
import contact63
import primary
import route127
from airdive.planner import PlanningError
from bearing104 import execute as prior
from primary import need
from scripts import fixture_routes as geom


def section(m, d, z, u, mid, span):
    """Fit the front and top independently. No synthetic points or clipping."""
    body = m & (abs(u - mid) < .30 * span)
    need(body.sum() >= 32, "sparse rectangular grip")
    front = float(np.quantile(d[body], .20))
    top = float(np.quantile(z[body], .85))
    vertical = body & (abs(d - front) < .001)
    horizontal = body & (abs(z - top) < .001)
    for side in (vertical & ~horizontal, horizontal & ~vertical):
        need(side.sum() >= 10 and np.ptp(u[side]) > .40 * span and
             np.min(u[side]) < mid - .012 and np.max(u[side]) > mid + .012,
             "single surface or sparse grip")
    # Every mid-body point must belong to the supported front or top plane.
    err = np.minimum(abs(d[body] - front), abs(z[body] - top))
    need(np.max(err) < .001 and np.count_nonzero(horizontal & vertical) >= 1,
         "unresolved rectangular section")
    height = top - float(np.min(z[vertical]))
    thickness = float(np.max(d[horizontal])) - front
    need(.009 < height < .036 and .008 < thickness < .030 and
         .4 < thickness / height < 1.8, "inconsistent rectangular profile")
    # Confirm both surfaces where the fingers will actually close.
    pad = abs(u - mid) < .012
    for face in (vertical, horizontal):
        narrow = face & pad
        need(narrow.sum() >= 6 and np.ptp(u[narrow]) > .012 and
             np.min(u[narrow]) < mid - .004 and np.max(u[narrow]) > mid + .004,
             "pinch outside observation")
    need(np.ptp(z[vertical & pad]) > .50 * height and
         np.ptp(d[horizontal & pad]) > .45 * thickness, "weak pinch support")
    return dict(front_m=front, top_m=top, height_m=height, thickness_m=thickness,
                rms_m=float(np.sqrt(np.mean(err**2))), max_error_m=float(np.max(err)),
                front_pixels=int(vertical.sum()), top_pixels=int(horizontal.sum()))


def backing(v, d, u, z, h, mid, span, plane):
    """An inset needs an independent, connected backing on each side."""
    parts = []
    for s in (-1, 1):
        band = v & (abs(u - mid) < .5 * span) & ((z - h) * s > .018) & ((z - h) * s < .060)
        need(band.sum() >= 16 and np.ptp(d[band]) < .002, "mixed local backing")
        patch = contact63.connected(band, 16)
        need(np.ptp(u[patch]) >= .75 * span and
             min(u[patch]) < mid - .012 and max(u[patch]) > mid + .012,
             "narrow local backing")
        parts.append((float(np.median(d[patch])), int(patch.sum())))
    local = .5 * (parts[0][0] + parts[1][0])
    # An independent inset, not an enlarged tolerance for the global panel.
    need(abs(parts[0][0] - parts[1][0]) < .001 and 0 < local - plane < .030,
         "conflicting inset faces")
    return local, parts


def describe(o, plan, m, cloud, valid, v, n, t, d, u, plane):
    z = cloud[:, :, 2]
    iy, ix = np.where(m)
    lo, hi = np.quantile(u[m], [.03, .97])
    mid, span = float((lo + hi) * .5), float(hi - lo)
    dz = np.ptp(np.quantile(z[m], [.03, .97]))
    need(m.sum() >= 30 and min(ix.min(), iy.min(), 255 - ix.max(), 255 - iy.max()) >= 3
         and lo > .055 and .065 < span < .36 and dz < .035 and span > 2 * dz,
         "unresolved or clipped competing protrusion")
    shape = section(m, d, z, u, mid, span)
    level = shape["top_m"] - shape["height_m"] * .5
    centre = shape["front_m"] + shape["thickness_m"] * .5
    local, parts = backing(v, d, u, z, level, mid, span, plane)
    gap = local - centre
    need(.016 < gap < .075 and gap > .5 * max(shape["height_m"], shape["thickness_m"]) + .012,
         "insufficient finger clearance")
    for sign in (-1, 1):
        end = m & ((u - mid) * sign > .32 * span)
        need(end.sum() >= 3 and np.median(abs(z[end] - level)) < .014, "unbalanced grip")
    deck = valid & (abs(z - o.table_z) < .006) & (abs(u - mid) < .60 * span) & (abs(d - local) < .15)
    need(deck.sum() >= 16 and np.ptp(u[deck]) > .50 * span, "missing countertop")
    point = o.arms["right"].xyz + centre * n + mid * t * primary.side_for(o.instruction)
    point[2] = level
    # Pitches in the legacy controller assume radius = height/2. Never enlarge
    # its clearance estimate beyond either the measured gap or the projection.
    projection = min(local - shape["front_m"], gap + shape["height_m"] * .5)
    rail = geom.Rail(point, n, math.atan2(n[1], n[0]) - math.pi / 2, shape["height_m"], projection)
    primary.corroborate((rail, m), plan, shape)
    need(shape["inside_source"] == int(m.sum()), "incomplete column proposal")
    path = column66.clearance(cloud, valid, o, rail)
    high = point - .12 * n + .26 * geom.UP
    reach = max(np.linalg.norm(o.arms["right"].xyz - p) for p in (point, high))
    shape.update(pixels=int(m.sum()), point=point.tolist(), mid_m=mid, span_m=span,
                 backing_m=local, panels=parts, clearance_m=gap, projection_m=projection,
                 floor_margin_m=float(z[m].max() + .26 - o.table_z),
                 path=path, reach_m=float(reach))
    return rail, shape


def choose(o, plan, audit):
    primary.validate(o)
    primary.check_proposal(plan)
    need(plan.action == "press" and .4 <= o.arms["right"].opening <= 1., "not an open-hand side proposal")
    cloud, valid = primary.crop(o.camera, (0, 0, 1000, 1000))
    z = cloud[:, :, 2]
    v = valid & (z > o.table_z - .65) & (z < o.table_z - .055)
    n, t, d, u, plane = primary.panel(o, cloud, v, audit)
    mask = v & (u > .015) & (u < .85) & (plane - d > .012) & (plane - d < .085)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    # Keep every substantial protrusion including possible non-horizontal competitors.
    regions = [labels == j for j in range(1, count) if stats[j, cv2.CC_STAT_AREA] >= 8]
    need(len(regions) >= 3, "insufficient repeated geometry")
    regions.sort(key=lambda m: -float(np.median(z[m])))
    rows = [describe(o, plan, m, cloud, valid, v, n, t, d, u, plane) for m in regions]
    details = audit["sections"] = [e for _, e in rows]
    for key, limit in (("mid_m", .010), ("front_m", .004), ("backing_m", .003),
                       ("span_m", .010), ("height_m", .004), ("thickness_m", .004)):
        need(np.ptp([e[key] for e in details]) < limit, "mismatched column " + key)
    steps = -np.diff([e["point"][2] for e in details])
    need(min(steps) > .10 and np.ptp(steps) < .010, "irregular height spacing")
    rail, first = rows[0]
    need(first["reach_m"] < .95 and first["path"]["traversable"], "upper transfer blocked")
    # A collision on another path must never disambiguate the requested grip.
    need(all(e["floor_margin_m"] < -.018 for e in details[1:]), "alternate transfer not excluded")
    # Check the descent to prealignment on the unmodified cloud as well.
    diff = cloud[valid] - rail.point
    depth, lateral, height = diff @ n, diff @ t, diff[:, 2]
    gap = np.sqrt((depth + .12)**2 + lateral**2 + (height - np.clip(height, .03, .26))**2)
    audit["descent_m"] = float(gap.min())
    need(gap.min() >= .075 and not np.any((abs(lateral) < .020) & (abs(height) < .050) &
                                         (depth < -.012)), "obstruction near grip")
    return rail


def execute(servo, o, pending, detail, *, enabled):
    try:
        return prior(servo, o, pending, detail, enabled=True)
    except PlanningError as original:
        geo, recovery = detail.get("geometry") or {}, detail.get("recovery") or {}
        if (not enabled or str(original) != column66.REFUSAL or servo.done or servo.env.steps or servo.log
                or detail.get("approved") is not False or "rescue" in detail or detail.get("model_rejection")
                or geo.get("horizontal_regions", 0) < 3 or recovery.get("admitted") is not False
                or recovery.get("declined") != "no coherent foreground over fascia"):
            raise
        review = detail["flat_column"] = dict(accepted=False)
        try:
            hand, plan = servo.env.proprio()["right"], pending.result()
            need(np.array_equal(hand.xyz, o.arms["right"].xyz) and hand.opening == o.arms["right"].opening,
                 "stale hand position")
            need(detail.get("action") == plan.action and detail.get("source") == list(plan.source),
                 "proposal mismatch")
            rail = choose(o, plan, review)
        except (PlanningError, ArithmeticError, AttributeError, IndexError, KeyError, ValueError, TypeError,
                np.linalg.LinAlgError, cv2.error) as exc:
            review["declined"] = str(exc)
            raise original from exc
    review["accepted"] = True
    geom.preapproach(servo, rail)
    if not servo.done:
        need(servo.env.proprio()["right"].opening >= .8, "hand not open after prealignment")
        geom.pull_drawer(servo, rail, approached=True)


def rollout(env, obs, planner, mode, max_plans, *, enabled=True, record=None):
    """Serial paired evaluation. Off = previous route127, on = post-refusal extension."""
    with patch.object(route127.bearing104, "execute", execute if enabled else prior):
        return route127.rollout(env, obs, planner, mode, max_plans, enabled=True, record=record)


def fingerprint():
    return hashlib.sha256(bytes.fromhex(route127.fingerprint()) + Path(__file__).read_bytes()).hexdigest()


eligible = route127.eligible
kitchen_target = route127.kitchen_target
