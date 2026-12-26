"""Geometric manipulation skills for articulated fixtures and tabletop objects.

The agent-view camera supplies all observations. Dimensions and clearances
are in metres. The tabletop frame has X pointing towards the viewer. These
skills assume high-contrast, nearly neutral metal hardware and front-facing
cooktops. Colour, size and contact heuristics may fail with unfamiliar assets.
"""
from __future__ import annotations

import cv2
import numpy as np


def _scene(obs):
    """Return a dense point cloud with height relative to the table."""
    cam = obs.camera
    r, c = np.indices(cam.depth.shape)
    rays = np.stack((c, r, np.ones_like(c)), -1) @ np.linalg.inv(cam.K).T
    xyz = rays * cam.depth[..., None] @ cam.T[:3, :3].T + cam.T[:3, 3]
    xyz[cam.depth <= 0] = np.nan
    xyz[..., 2] -= obs.table_z
    rgb = cam.rgb.astype(float)
    return xyz, rgb.transpose(2, 0, 1)


def _parts(xyz, mask, pixels=20):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(mask & np.isfinite(xyz).all(-1)))
    for k in range(1, count):
        if stats[k, 4] < pixels:
            continue
        pts = xyz[labels == k]
        lo, hi = np.percentile(pts, (1, 99), axis=0)
        yield pts, (lo + hi) / 2, hi - lo


def _move(servo, pos, width, name, yaw=0., **kw):
    if not servo.done:
        servo.move('right', np.asarray(pos), width, yaw, name, **kw)


def knob(obs, *, vertical=False):
    """Find a raised, elongated control by size above the stove surface."""
    xyz, (r, g, b) = _scene(obs)
    z = xyz[..., 2]
    mask = (r == g) & (g == b) & (r < 95) & (z > .032) & (z < .075)
    for pts, center, (dx, dy, dz) in _parts(xyz, mask):
        if vertical:
            dx, dy = dy, dx
        if .045 < dx < .115 and .011 < dy < .04 and .012 < dz < .04:
            center[2] += obs.table_z
            return center
    return None


def switch(obs, servo, *, off=False):
    p = knob(obs, vertical=off)
    if p is None:
        return False
    start, end = (1.57, -.08) if off else (0., 1.65)
    _move(servo, p+[0, 0, .115], 1, 'knob approach', start)
    _move(servo, p, 1, 'straddle dial', start, tolerance=.004, limit=20)
    _move(servo, p, 0, 'grasp dial', start, dwell=10, limit=14)
    for delta in (.44, .88, 1.32, 1.65):
        angle = start - delta if off else delta
        _move(servo, p, 0, 'turn dial', angle, dwell=7, limit=10)
    _move(servo, p, 1, 'release dial', end, dwell=9, limit=12)
    _move(servo, p+[0, 0, .14], 1, 'clear dial', end)
    return True


def push_plate(obs, servo):
    """Slide a rimmed plate laterally, then push it towards the cooktop."""
    xyz, (r, g, b) = _scene(obs)
    z = xyz[..., 2]
    ring = (r-g > 20) & (r > 100) & (z > .008) & (z < .025)
    source = next((mid for _, mid, (dx, dy, _) in _parts(xyz, ring)
                   if .09 < dx < .17 and .09 < dy < .17), None)
    enamel = (r > 170) & (g > 170) & (b > 170) & (z > .02) & (z < .05)
    stove = next((mid for _, mid, (dx, dy, _) in _parts(xyz, enamel)
                  if .12 < dx < .24 and .12 < dy < .24), None)
    if source is None or stove is None:
        return False
    v = np.sign(stove[1]-source[1])
    start = np.array([source[0], source[1]-.078*v, obs.table_z+.012])
    end = start.copy()
    end[1] = stove[1]-.065*v
    tilt = -.55*v
    _move(servo, start+[0, 0, .16], 0, 'flank plate', np.pi/2, pitch=tilt)
    _move(servo, start, 0, 'touch table', np.pi/2, pitch=tilt, tolerance=.004, limit=16)
    for p in np.linspace(start, end, 9)[1:]:
        _move(servo, p, 0, 'slide plate', np.pi/2, pitch=tilt, tolerance=.005, limit=7)
    if not servo.done:
        _move(servo, end+[0, 0, .125], 0, 'clear plate', np.pi/2)
        edge = np.array([source[0]+.095, stove[1], start[2]])
        _move(servo, edge+[0, 0, .1], 0, 'circle plate')
        _move(servo, edge, 0, 'lower behind plate')
        for x in np.linspace(edge[0], stove[0]+.20, 8)[1:]:
            _move(servo, [x, edge[1], edge[2]], 0, 'align plate', limit=8)
    return True


def handles(obs):
    """Locate horizontal metal bars independently of drawer travel."""
    xyz, (r, g, b) = _scene(obs)
    z = xyz[..., 2]
    mask = (r == g) & (g == b) & (r > 40) & (g < 150) & (z > .02) & (z < .24)
    out = []
    # Bars may touch in the camera view but are separated in height.
    for pts, _, spread in _parts(xyz, mask, 45):
        if spread[1] > .05:
            continue
        pts = pts[pts[:, 2].argsort()]
        groups = np.split(pts, np.flatnonzero(np.diff(pts[:, 2]) > .012) + 1)
        for group in groups:
            lo, hi = np.percentile(group, (3, 97), axis=0)
            dx, dy, dz = hi-lo
            if .06 < dx < .11 and .006 < dy < .045 and .005 < dz < .026:
                center = (lo+hi)/2
                center[2] += obs.table_z
                out.append(center)
    return sorted(out, key=lambda p: p[2])


def drawer(obs, servo, instruction):
    """Pull or push a selected bar. Use the hand position to track travel."""
    from .bowls import locate, transfer
    hs = handles(obs)
    if len(hs) != 3:
        return False
    n = 1 if 'middle' in instruction else 0 if 'bottom' in instruction else 2
    h = hs[n].copy()
    # The median of three bars estimates the closed front even when one
    # drawer starts open. Both left and right cabinets face the work area.
    closed = np.median(np.stack(hs)[:, 1])
    v = 1. if closed < 0 else -1.
    src = locate(obs)['bowl']
    if 'bowl' in instruction and not src:
        return False
    if 'open' in instruction and (h[1]-closed)*v < .035:
        pitch = -v * (1.38 if n < 2 else 1.12)
        h[1] += .008*v
        _move(servo, h+[0, v*.1, .1], 1, 'align wrist', pitch=pitch)
        _move(servo, h+[0, v*.055, 0], 1, 'seek handle', pitch=pitch)
        _move(servo, h, 1, 'hook handle', pitch=pitch, tolerance=.005, limit=18)
        _move(servo, h, 0, 'close grip', pitch=pitch, dwell=10, limit=14)
        for d in (.03, .065, .1, .14, .165):
            _move(servo, h+[0, v*d, 0], 0, 'pull drawer', pitch=pitch, limit=8)
        if servo.done:
            return True
        h = servo.env.proprio()['right'].xyz.copy()
        _move(servo, h, 1, 'release pull', pitch=pitch, dwell=9)
        _move(servo, h+[0, v*.04, .12], 1, 'clear pull', pitch=pitch)
    if 'bowl' in instruction and not servo.done:
        dst = h + [0, -v*.09, -.024]
        if n == 2:
            # On a crowded table the opened drawer can overlap the rim.
            # Draw the bowl into the free aisle before lifting it.
            start = src[0] + [-.046, 0, -.026]
            finish = dst + [-.046, 0, .042]
            yaw = np.pi/2
            high = dst[2]+.105
            # When the exposed end of the rim is too close to the cabinet,
            # clear the edge with the fully open hand before reaching in.
            tight = h[0]-start[0] < .195 and (src[0][1]-h[1])*v < .025
            edge = start.copy()
            if tight:
                edge[0] = h[0]-.195
            _move(servo, [*edge[:2], high], 1, 'above bowl', yaw, tolerance=.007)
            if tight:
                _move(servo, edge+[0, 0, .061], 1, 'pass cabinet', yaw)
            _move(servo, start, 1, 'lower rim', yaw, tolerance=.003)
            _move(servo, start, 0, 'grasp rim', yaw, dwell=12)
            aisle = start + [-.02, .065*v, .018]
            _move(servo, aisle, 0, 'draw clear of drawer', yaw)
            _move(servo, [*aisle[:2], high], 0, 'lift bowl', yaw)
            _move(servo, [*finish[:2], high], 0, 'above drawer', yaw)
            _move(servo, finish, 0, 'place bowl', yaw, limit=19)
            _move(servo, finish, 1, 'release bowl', yaw, dwell=10)
        else:
            transfer(servo, src[0], dst, side=v)
    if 'close' in instruction and not servo.done:
        start = h + [0, v*.047, 0]
        _move(servo, start+[0, 0, .17], 0, 'align drawer', np.pi/2, pitch=-v*.73)
        _move(servo, start, 0, 'outside drawer', np.pi/2, pitch=-v*.73)
        for progress in np.linspace(0., 1., 10)[1:]:
            y = start[1] + progress*(closed-start[1]-v*.012)
            tilt = -v*(.73 + .21*progress**2)
            _move(servo, [h[0], y, h[2]], 0, 'close drawer', np.pi/2, limit=12, pitch=tilt)
    return True


def _bottle(xyz, rgb):
    """Pinch the neck, compensating for seeing only its front surface."""
    r, g, b = rgb
    z = xyz[..., 2]
    glass = (r < 18) & (g < 25) & (g > r) & (g > b) & (z > .015) & (z < .20)
    for pts, center, (dx, dy, dz) in _parts(xyz, glass, 70):
        if .01 < dx < .06 and .025 < dy < .065 and dz > .105:
            neck = pts[pts[:, 2] > np.max(pts[:, 2])-.04]
            xy = np.median(neck[:, :2], axis=0)
            return np.r_[xy-[.005, 0], np.max(pts[:, 2])-.028]


def _packet(xyz, rgb):
    r, g, b = rgb
    z = xyz[..., 2]
    blue = (b-r > 10) & (b > g) & (z > .009) & (z < .035)
    for pts, center, (dx, dy, dz) in _parts(xyz, blue, 50):
        if .052 < dx < .105 and .025 < dy < .055:
            center[2] = np.max(pts[:, 2])*.55
            return center


def _shelf(xyz, rgb):
    r, g, b = rgb
    z = xyz[..., 2]
    wood = (r-g > 10) & (g-b > 9) & (b > 38) & (z > .20) & (z < .38)
    for pts, center, (dx, dy, dz) in _parts(xyz, wood, 120):
        if .21 < dx < .36 and .08 < dy < .18 and .05 < dz < .13:
            return center


def carry(obs, servo, item, target):
    from .bowls import locate
    xyz, rgb = _scene(obs)
    src = (_bottle if item == 'bottle' else _packet)(xyz, rgb)
    if src is None:
        return False
    if target == 'rack':
        end = _shelf(xyz, rgb)
        if end is None:
            return False
        end[2] += obs.table_z
    else:
        destinations = locate(obs)[target]
        if not destinations:
            return False
        end = destinations[0].copy()
    end[2] += src[2]+.012
    src[2] += obs.table_z
    high = max(src[2]+.105, end[2]+.055)
    _move(servo, [*src[:2], src[2]+.115], 1, 'above '+item)
    _move(servo, src, 1, 'lower to '+item, tolerance=.003)
    _move(servo, src, 0, 'pinch '+item, dwell=12)
    _move(servo, [*src[:2], high], 0, 'lift '+item)
    _move(servo, [*end[:2], high], 0, 'over '+target)
    _move(servo, end, 0, 'place '+item)
    _move(servo, end, 1, 'release '+item, dwell=10)
    _move(servo, [*end[:2], high], 1, 'clear '+target)
    return True


def handle(obs, servo, instruction: str) -> bool:
    """A true return indicates a dispatched skill. Only the environment scores it."""
    text = instruction.lower()
    if 'plate' in text and 'stove' in text and ('push' in text or 'front' in text):
        return push_plate(obs, servo)
    if ('turn' in text or 'switch' in text) and 'stove' in text and 'pot' not in text:
        return switch(obs, servo, off='off' in text.split())
    if 'drawer' in text and ('open' in text or 'close' in text):
        return drawer(obs, servo, text)
    text = text.replace('top of the drawer', 'top of the cabinet')
    if 'bottle' in text:
        for target in ('cabinet', 'rack', 'bowl', 'plate'):
            if target in text:
                return carry(obs, servo, 'bottle', target)
    if 'cream cheese' in text:
        for target in ('bowl', 'rack'):
            if target in text:
                return carry(obs, servo, 'packet', target)
    if 'plate' in text and 'bowl' not in text and 'mug' not in text:
        from .bowls import locate, transfer
        target = next((name for name in ('stove', 'cabinet') if name in text), None)
        if target:
            scene = locate(obs)
            if scene['plate'] and scene[target]:
                transfer(servo, scene['plate'][0], scene[target][0], plate=True)
                return True
    return False
