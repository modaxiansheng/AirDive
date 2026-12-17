"""Geometry fallbacks for recoloured cabinets, bottles and horizontal dials."""
import numpy as np
from airdive_v3 import fixtures as base


def _cabinet(xyz):
    """Large level support and the horizontal bars protruding from its front."""
    x, y, z = xyz.transpose(2, 0, 1)
    for cloud, centre, span in base._parts(xyz, (z > .22) & (z < .235), 400):
        if not (.19 < span[0] < .36 and .13 < span[1] < .26 and span[2] < .011):
            continue
        direction = -np.sign(centre[1])
        edge = centre[1] + direction * span[1] / 2
        depth = direction * (y - edge)
        bars = xyz[(abs(x-centre[0]) < .065) & (depth > .005) & (depth < .06)
                   & (z > .025) & (z < centre[2])]
        bars = bars[bars[:, 2].argsort()]
        handles = []
        for group in np.split(bars, np.flatnonzero(np.diff(bars[:, 2]) > .012)+1):
            if len(group) < 45:
                continue
            lo, hi = np.percentile(group, (3, 97), axis=0)
            dx, dy, dz = hi-lo
            if .06 < dx < .11 and .006 < dy < .045 and .005 < dz < .026:
                handles.append((lo+hi)/2)
        if len(handles) == 3:
            return centre, direction, handles
    return None


def _neck(xyz):
    z = xyz[..., 2]
    for cloud, _, (dx, dy, dz) in base._parts(xyz, (z > .055) & (z < .28), 70):
        if not (.01 < dx < .065 and .025 < dy < .065 and dz > .075):
            continue
        top = cloud[:, 2].max()
        neck = cloud[cloud[:, 2] > top-.029, :2]
        if len(neck) > 12 and np.ptp(neck, axis=0).max() < .033:
            return np.r_[np.median(neck, axis=0)-[.004, 0], top-.035]


def handle(obs, servo, instruction):
    text = instruction.lower()
    # A pan placement requires the whole compound skill, not a dial alone.
    if 'pan' in text.split() and 'stove' in text:
        return False
    before = servo.env.steps
    if base.handle(obs, servo, instruction):
        return True
    if servo.env.steps != before or servo.done:
        return False
    if 'stove' in text and 'off' in text.split() and 'pot' not in text:
        # An off command need not start from a vertical dial. Align the
        # fingers to the measured bar before applying negative torque.
        p = base.knob(obs)
        if p is None:
            return False
        base._move(servo, p+[0, 0, .115], 1, 'knob approach')
        base._move(servo, p, 1, 'straddle dial', tolerance=.004, limit=20)
        base._move(servo, p, 0, 'grasp dial', dwell=10, limit=14)
        for delta in (.44, .88, 1.32, 1.65):
            base._move(servo, p, 0, 'turn dial', -delta, dwell=7, limit=10)
        base._move(servo, p, 1, 'release dial', -1.65, dwell=12)
        return True
    if 'drawer' not in text and 'cabinet' not in text:
        return False
    xyz, _ = base._scene(obs)
    found = _cabinet(xyz)
    if found is None:
        return False
    top, side, handles = found
    move = base._move
    if 'open' in text and 'middle' in text and 'and' not in text:
        h = handles[1] + [0, .008*side, obs.table_z]
        pitch = -1.38*side
        move(servo, h+[0, side*.1, .1], 1, 'align wrist', pitch=pitch)
        move(servo, h+[0, side*.055, 0], 1, 'seek handle', pitch=pitch)
        move(servo, h, 1, 'hook handle', pitch=pitch, tolerance=.005, limit=18)
        move(servo, h, 0, 'close grip', pitch=pitch, dwell=10, limit=14)
        for d in (.03, .065, .1, .14, .165):
            move(servo, h+[0, side*d, 0], 0, 'pull drawer', pitch=pitch, limit=8)
        return True
    if 'bottle' in text and 'top' in text:
        src = _neck(xyz)
        if src is None:
            return False
        dst = top + [0, 0, obs.table_z+src[2]+.012]
        src[2] += obs.table_z
        high = dst[2]+.055
        move(servo, src+[0, 0, .115], 1, 'above bottle')
        move(servo, src, 1, 'lower to bottle', tolerance=.003)
        move(servo, src, 0, 'pinch bottle', dwell=12)
        move(servo, [*src[:2], high], 0, 'lift bottle')
        move(servo, [*dst[:2], high], 0, 'over cabinet')
        move(servo, dst, 0, 'place bottle')
        move(servo, dst, 1, 'release bottle', dwell=10)
        move(servo, [*dst[:2], high], 1, 'clear cabinet')
        return True
    return False
