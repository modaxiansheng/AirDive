"""Optional post-refusal motion admission using the unchanged drawer and transfer geometry."""
from dataclasses import replace
import cv2
import numpy as np
import primary
import contact63
from airdive.geometry import crop
from airdive.planner import PlanningError
from primary import need
from scripts import fixture_routes as geom

REFUSAL = "ambiguous or absent horizontal bar"


def components(o):
    """Reconstruct every connected, protruding support on the requested side."""
    primary.validate(o)
    cloud, valid = crop(o.camera, (0, 0, 1000, 1000))
    height = cloud[:, :, 2] - o.table_z
    visible = valid & (height > -.65) & (height < -.055)
    n, t, depth, side, plane = primary.panel(o, cloud, visible, {})
    mask = visible & (side > .015) & (side < .85) & (plane-depth > .012) & (plane-depth < .085)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    regions = []
    for j in range(1, count):
        if stats[j, cv2.CC_STAT_AREA] < 8:
            continue
        segment = labels == j
        lo, hi = np.quantile(side[segment], [.03, .97])
        dz = np.ptp(np.quantile(height[segment], [.03, .97]))
        # Do not silently drop a second partial or clipped horizontal support.
        need(hi-lo > .035 and hi-lo > 2*dz and dz < .05, "unresolved competing protrusion")
        regions.append(segment)
    need(len(regions) == 2, "expected two complete protrusions")
    return cloud, valid, n, t, plane, regions


def fit_one(o, plan, m, other, n, plane):
    # Remove only the *other* support in a temporary copy. Nothing is filled.
    # Re-run all original bar, backing, visibility and reach checks. Re-estimating
    # the geometry must neither create new pixels nor change the support plane.
    isolated = o.camera.depth.copy()
    isolated[other] = 0.
    evidence = {}
    rail, fitted = primary.fit(replace(o, camera=replace(o.camera, depth=isolated)), evidence)
    need(np.array_equal(m, fitted), "unstable component")
    need(n @ rail.inward > .99999 and abs(evidence["panel_range"]-plane) < .002,
         "inconsistent support plane")
    primary.corroborate((rail, m), plan, evidence)
    need(evidence["inside_source"] == int(m.sum()), "model must cover both whole bars")
    need(evidence["residual_m"] < .001, "weak cylinder")
    return rail, evidence


def clearance(cloud, valid, o, rail):
    """Check the actual high waypoint used by preapproach against the *unmasked* scene."""
    hand = o.arms["right"].xyz
    high = rail.point - .12*rail.inward + .26*geom.UP
    delta = high - hand
    length = float(np.linalg.norm(delta))
    need(.03 < length < .94, "unverified transfer length")
    along = np.clip((cloud-hand) @ delta/(delta@delta), 0., 1.)
    gap = np.linalg.norm(cloud-hand-along[:, :, None]*delta, axis=2)
    outside = valid & (np.linalg.norm(cloud-hand, axis=2) > .13)
    need(outside.sum() >= 250, "sparse path evidence")
    closest = float(gap[outside].min())
    minimum = float(min(hand[2], high[2]) - o.table_z)
    return dict(transfer_height_m=minimum, nearest_m=closest, length_m=length,
                traversable=bool(minimum > .08 and closest >= .075))


def constrain(rails, checks, tangent):
    (a, ea), (b, eb) = rails
    d = a.point-b.point
    need(abs(d@tangent) < .020 and abs(d@a.inward) < .008 and abs(d[2]) > .10,
         "not one separated column")
    need(abs(ea["span_m"]-eb["span_m"]) < .02 and abs(a.width-b.width) < .005,
         "inconsistent grip sizes")
    eligible = [i for i, row in enumerate(checks) if row["traversable"]]
    need(len(eligible) == 1, "transfer not unique")
    k = eligible[0]
    # A blocked high path is never a reason to change to another handle.
    need(checks[1-k]["transfer_height_m"] <= .0, "insufficient height separation")
    return k


def choose(o, plan, out):
    """Requires the original proposal and an unqualified side-only imperative."""
    primary.check_proposal(plan)
    need(plan.action == "press" and primary.side_for(o.instruction) in (-1, 1), "not a side opener")
    need(.4 <= o.arms["right"].opening <= 1., "closed hand")
    cloud, valid, n, t, plane, regions = components(o)
    rails = [fit_one(o, plan, m, regions[1-i], n, plane) for i, m in enumerate(regions)]
    checks = [clearance(cloud, valid, o, rail) for rail, _ in rails]
    out["paths"] = [dict(**chk, pixels=ev["visible"], in_proposal=ev["inside_source"],
                         span_m=ev["span_m"], residual_m=ev["residual_m"])
                    for chk, (_, ev) in zip(checks, rails)]
    which = constrain(rails, checks, t)
    out["selected"] = which
    return rails[which][0]


def execute(servo, o, pending, detail, *, enabled):
    """Run the complete review policy on both arms and inspect a single no-command refusal."""
    try:
        return contact63.execute(servo, o, pending, detail, enabled=True)
    except PlanningError as original:
        recovery = detail.get("recovery") or {}
        geometry = detail.get("geometry") or {}
        if (not enabled or str(original) != REFUSAL or servo.done or servo.env.steps or servo.log
                or detail.get("approved") or "rescue" in detail or detail.get("model_rejection")
                or geometry.get("horizontal_regions") != 2 or recovery.get("admitted") is not False
                or recovery.get("declined") != "no coherent foreground over fascia"):
            raise
        review = detail["rescue"] = dict(branch="column", refusal=REFUSAL, accepted=False)
        try:
            now = servo.env.proprio()["right"]
            need(np.array_equal(now.xyz, o.arms["right"].xyz) and now.opening == o.arms["right"].opening,
                 "stale hand position")
            rail = choose(o, pending.result(), review)
        except PlanningError as exc:
            review["declined"] = str(exc)
            raise original
        except (ArithmeticError, AttributeError, IndexError, ValueError, TypeError, np.linalg.LinAlgError, cv2.error):
            review["declined"] = "invalid observations"
            raise original
    review["accepted"] = True
    geom.preapproach(servo, rail)
    if servo.done:
        return
    need(servo.env.proprio()["right"].opening >= .8, "hand not open after prealignment")
    geom.pull_drawer(servo, rail, approached=True)
