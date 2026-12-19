"""One measured, non-retriable button stroke for the X5 simulation host."""

from __future__ import annotations

import math

from airdive_lean.regions import require


def press_once(observe, record, table_z, xyz, arm=None, yaw=0.):
    """Yield Session commands for one stroke and return the arm home.

    xyz is the observed cap centre at its unpressed top, in world metres.
    yaw is the closing direction in degrees. The caller supplies a free arm
    and forwards every tool response, including a possible contact stop.
    Only the simulator can decide whether this motion registered a press.
    """
    x, y, top = map(float, xyz)
    table, angle = float(table_z), float(yaw)
    require(all(map(math.isfinite, (x, y, top, table, angle))), "invalid button pose")
    require(.019 <= top-table <= .155, "unsupported button height")
    if arm is None:
        arm = "left" if x < 0 else "right"
    require(arm in ("left", "right"), "unknown pressing arm")
    angle = (angle + 90.) % 180. - 90.

    def checked(command, contact=False):
        reply = yield command
        require(reply and "error" not in reply and not reply.get("truncated")
                and not reply.get("ik_error") and reply.get("arm") == arm,
                "press tool refused")
        require("closest one" not in (reply.get("note") or ""), "approximate press IK")
        if command["op"] != "grip":
            if contact:
                require(reply.get("steps_used", 0) > 0 and reply.get("path") == "line"
                        and reply.get("orientation_error_deg", math.inf) <= 5.,
                        "invalid contact motion")
            else:
                require(reply.get("reached") and not reply.get("blocked"), "press path incomplete")
        return reply

    def move(dz, approach=False, contact=False):
        msg = dict(op="move_pose", arm=arm, xyz=[x, y, top+dz], pitch=90.,
                   yaw=angle, gripper=-1 if approach else 1, path="auto" if approach else "line")
        return (yield from checked(msg, contact))

    def measure():
        hand = observe().arms[arm]
        height = float(hand.xyz[2])-top
        offset = math.hypot(float(hand.xyz[0])-x, float(hand.xyz[1])-y)
        gap = float(hand.opening)
        require(math.isfinite(height) and math.isfinite(offset) and 0 <= gap <= 1,
                "invalid button feedback")
        return height, offset, gap

    entry = yield from move(.067, approach=True)
    angle = float(entry["yaw"])  # preserve the empty-hand IK branch after closing
    yield from checked(dict(op="grip", arm=arm, gripper=1))
    yield from move(.026)
    z, drift, gap = measure()
    require(.018 <= z <= .035 and drift <= .006 and gap <= .09, "uncertain press approach")

    # The fingertips extend 13 mm past the commanded grasp point. Use one
    # monotone descent, stopping on contact resistance. Never retry a stroke.
    floor = max(-.009, table + .016 - top)
    reason = None
    depth = None
    for dz in (.014, .010, .006, .002, -.002, -.006, -.009):
        target = max(dz, floor)
        reply = yield from move(target, contact=True)
        z, drift, gap = measure()
        record("press_sample", arm=arm, target=target, z=z, drift=drift,
               opening=gap, blocked=reply.get("blocked", False))
        depth = z
        if drift > .008 or gap > .20 or z < -.015:
            reason = "unsafe press deviation"
            break
        if reply.get("blocked") or not reply.get("reached") or z-target > .006 or gap > .045:
            if z > .003:
                reason = "premature press obstruction"
            break
        if target == floor:
            break

    yield from move(.026)
    z, drift, gap = measure()
    record("press_release", arm=arm, deepest_z=depth, z=z, drift=drift, opening=gap)
    require(z >= .018 and drift <= .009 and gap <= .09, "uncertain button release")
    yield from move(.067)
    yield from checked(dict(op="grip", arm=arm, gripper=-1))
    yield from checked(dict(op="home", arm=arm))
    require(reason is None, reason)
    require(depth <= .003, "insufficient button travel")
