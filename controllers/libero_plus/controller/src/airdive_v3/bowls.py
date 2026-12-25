"""RGB-D rim fitting and offset grasps for tableware."""
from __future__ import annotations

import re

import cv2
import numpy as np


def _components(mask, minimum=30, grow=0):
    m = mask.astype(np.uint8)
    if grow:
        m = cv2.dilate(m, np.ones((grow, grow), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    for k in np.argsort(-stats[:, 4]):
        if k and stats[k, 4] >= minimum:
            x, y, w, h = stats[k, :4]
            box = np.s_[y:y+h, x:x+w]
            rows, cols = np.nonzero((labels[box] == k) & mask[box])
            yield rows + y, cols + x


def _circle(xy):
    A = np.column_stack((xy*2, np.ones(len(xy))))
    x, y, c = np.linalg.lstsq(A, (xy*xy).sum(axis=1), rcond=None)[0]
    return np.array([x, y]), np.sqrt(max(0., c+x*x+y*y))


def _rims(mask, points):
    """Fit circles to fragments of bright brass trim, rejecting clutter."""
    found = []
    for grow in (5, 9, 15):
        for ix in _components(mask, grow=grow):
            cloud = points[ix]
            if len(cloud) < 13:
                continue
            xy, radius = _circle(cloud[:, :2])
            error = np.abs(np.linalg.norm(cloud[:, :2]-xy, axis=1)-radius)
            if not .043 < radius < .07 or np.median(error) > .0025:
                continue
            if all(np.linalg.norm(xy-v[:2]) > radius for v in found):
                found.append(np.r_[xy, np.median(cloud[:, 2])])
    return found


def locate(obs):
    """World XYZ of each visible centre, with Z measured at the top surface."""
    c = obs.camera
    yy, xx = np.indices(c.depth.shape)
    rays = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    p = rays @ (c.T[:3, :3] @ np.linalg.inv(c.K)).T * c.depth[..., None] + c.T[:3, 3]
    z = p[:, :, 2] - obs.table_z
    r, g, b = np.moveaxis(c.rgb.astype(np.int16), -1, 0)
    valid = (z > .002) & (z < .34) & np.isfinite(z) & (c.depth > 0)
    trim = valid & (z > .032) & (r-b > 23) & (g-b > 20) & (abs(r-g) < 5)
    out = dict(bowl=_rims(trim, p), plate=[], stove=[], cookie=[], ramekin=[], cabinet=[])
    # Low objects are separated by the plane of the table.
    for ix in _components(valid & (z < .021), minimum=180):
        cloud = p[ix]
        lo, hi = np.quantile(cloud, [.01, .99], axis=0)
        small, large = sorted((hi-lo)[:2])
        mean = c.rgb[ix].mean(axis=0)
        top = np.r_[(lo[:2]+hi[:2])/2, hi[2]]
        if .096 < small and large < .16 and mean[0] > 130 and mean[0] > mean[2]+8:
            out['plate'].append(top)
        elif .035 < small and large < .115 and mean[0] > mean[2]+25:
            out['cookie'].append(top)
    # Segment flat horizontal tops by colour and height. Reject edges and
    # vertical panels by requiring two significant horizontal dimensions.
    grey = (abs(r-g) < 8) & (abs(g-b) < 8)
    if not out['bowl']:
        # Untrimmed stoneware: detect a round rim above a concave interior.
        # Remove the low stove surface before fitting the upper ring.
        for ix in _components(grey & valid & (z > .036), minimum=100, grow=2):
            cloud = p[ix]
            top = np.quantile(cloud[:, 2], .992)
            edge = cloud[cloud[:, 2] > top-.003, :2]
            if len(edge) < 25 or g[ix].mean() > 159:
                continue
            xy, radius = _circle(edge)
            if not .047 < radius < .061:
                continue
            error = np.abs(np.linalg.norm(edge-xy, axis=1)-radius)
            # A low bowl's interior can be below the binarization plane.
            core = (p[..., 0]-xy[0])**2 + (p[..., 1]-xy[1])**2 < .035**2
            inside = p[..., 2][core & valid]
            if (np.median(error) < .0035 and len(inside) > 30
                    and .007 < top-np.median(inside) < .055):
                out['bowl'].append(np.r_[xy, top])
    layers = [
        ('stove', grey & (z > .025) & (z < .033) & (g < 145), .075, .16),
        ('cabinet', (g < 60) & (z > .2) & (z < .24), .13, .40),
        ('ramekin', grey & (z > .034) & (z < .046) & (g > 100), .055, .102),
    ]
    for kind, mask, minimum, maximum in layers:
        if kind == 'ramekin':
            # Adjacent vessels can form a single connected grey surface.
            # Subtract only the footprint between each visible rim and its base.
            for rim in out['bowl']:
                inside = ((p[..., 0]-rim[0])**2 + (p[..., 1]-rim[1])**2) < .054**2
                mask &= ~(inside & (p[..., 2] > rim[2]-.05))
        for ix in _components(mask & valid, minimum=80, grow=3):
            cloud = p[ix]
            lo, hi = np.quantile(cloud, [.01, .99], axis=0)
            small, large = sorted((hi-lo)[:2])
            if minimum < small and large < maximum:
                xy = (lo[:2]+hi[:2])/2
                if kind in ('ramekin', 'stove') and any(
                    np.linalg.norm(xy-v[:2]) < .07 and v[2] < hi[2]+.035 for v in out['bowl']
                ):
                    continue
                out[kind].append(np.r_[xy, hi[2]])
    out['stove'] = [v for v in out['stove'] if not any(
        np.linalg.norm(v[:2]-u[:2]) < .07 for u in out['ramekin']
    )]
    return out


def _parse(instruction):
    """Recognize a moved bowl and a support, preserving the source relation."""
    text = ' '.join(re.findall('[a-z]+', instruction.lower()))
    replacements = [
        ('adjacent to|beside|alongside|close to|near(?:est to)?|by the side of|nearby', 'next to'),
        ('top layer of (?:the )?(?:wooden )?cabinet', 'top drawer'),
        ('in between', 'between'),
        ('stovetop|cooktop|burner|hob|cooker|hot plate', 'stove'),
        ('cupboard|chest of drawers', 'cabinet'),
        ('biscuit|cookies', 'cookie'),
        ('small ceramic dish|souffle dish|ramequin', 'ramekin'),
        ('saucer|dish|platter', 'plate'),
        ('middle of the table|middle of the tabletop|table middle|tabletop middle|center of the table', 'table center'),
    ]
    for pattern, replacement in replacements:
        text = re.sub(r'\b(?:'+pattern+r')\b', replacement, text)
    before, noun, after = text.partition('bowl')
    if not noun or re.search(r'\b(mug|cream cheese|wine|milk|soup|bottle|jar|plate|drawer)\b', before):
        return None
    supports = list(re.finditer(r'\b(plate|stove|cabinet|drawer)\b', after))
    if not supports or supports[-1][0] == 'drawer':
        return None
    last = supports[-1]
    if re.search(r'\b(and|then|inside|close|open)\b', after[last.end():]):
        return None
    source = after[:last.start()].strip()
    if 'drawer' in source and ('inside' in source or last[0] != 'plate'):
        return None
    return source, last[0]


def _select(scene, instruction, table_z):
    bowls = scene['bowl']
    if not bowls:
        return None
    if len(bowls) == 1:
        return bowls[0]
    clause = instruction.split(' and place')[0]
    if 'between' in clause and scene['plate'] and scene['ramekin']:
        ref = (scene['plate'][0] + scene['ramekin'][0])/2
    elif 'next to' in clause:
        kind = next((k for k in ('plate', 'ramekin', 'cookie') if k in clause), None)
        if not kind or not scene[kind]:
            return None
        ref = scene[kind][0]
    elif 'center' in clause or 'centre' in clause:
        ref = np.zeros(2)
    else:
        # When a dish hides its support, identify the support by elevation.
        for kind, thickness in [('drawer', .16), ('cabinet', .22), ('ramekin', .035),
                                ('stove', .03), ('cookie', .018)]:
            if kind in clause:
                return min(bowls, key=lambda p: abs(p[2]-table_z-.05-thickness))
        return None
    choose = max if re.search(r'\bnot (?:between|next to)\b', clause) else min
    return choose(bowls, key=lambda p: np.linalg.norm(p[:2]-ref[:2]))


def transfer(servo, src, dst, *, plate=False, side=None, yaw=0.):
    """Pinch the rim, retaining the grasp offset over the destination."""
    if side is None:
        side = -1 if src[1] > 0 else 1
    offset = np.array([-np.sin(yaw), np.cos(yaw)])*side*(.055 if plate else .046)
    grasp = np.r_[src[:2]+offset, src[2]-(.012 if plate else .026)]
    release = np.r_[dst[:2]+offset, dst[2]+(.018 if plate else .035)]
    ceiling = max(src[2], dst[2])+.105
    def move(phase, xyz, opening, dwell=0, tol=.007):
        if not servo.done:
            servo.move('right', xyz, opening, yaw, phase, dwell=dwell, tolerance=tol)
    move('approach', np.r_[grasp[:2], ceiling], 1)
    move('lower', grasp, 1, tol=.003)
    move('grasp', grasp, 0, dwell=12)
    move('lift', np.r_[grasp[:2], ceiling], 0)
    if np.linalg.norm(grasp[:2]-release[:2]) > .38:
        move('clear', np.r_[(grasp[:2]+release[:2])/2, ceiling], 0)
    move('transport', np.r_[release[:2], ceiling], 0)
    move('place', release, 0, tol=.005)
    move('release', release, 1, dwell=12)
    move('retract', np.r_[release[:2], ceiling], 1)


def handle(obs, servo, instruction: str) -> bool:
    parsed = _parse(instruction)
    if not parsed:
        return False
    text, kind = parsed
    scene = locate(obs)
    src = _select(scene, text, obs.table_z)
    ambiguous = re.search(r'\b(next to|between|center|centre|drawer|cabinet|stove|ramekin|cookie)\b', text)
    need_view = src is None or not scene[kind] or (ambiguous and len(scene['bowl']) < 2)
    if need_view and getattr(servo, 'env', None) is not None:
        from .view import overhead

        alt = locate(overhead(servo.env, obs))
        for k, candidates in alt.items():
            if len(candidates) > len(scene[k]):
                scene[k] = candidates
        src = _select(scene, text, obs.table_z)
    if src is None or not scene[kind]:
        return False
    dst = scene[kind][0]
    # Prefer the inward side. Avoid closing on an adjacent vessel and keep
    # the wrist parallel to the drawer front when reaching inside.
    side = -1 if src[1] > 0 else 1
    if abs(src[1]) < .08 and abs(dst[1]) > .15 and dst[0] > src[0]-.10:
        side = -1 if dst[1] > 0 else 1
    finger = src[:2]+[0., .086*side]
    if any(np.linalg.norm(v[:2]-finger) < .065 for v in scene['ramekin']):
        side *= -1
    arm = obs.arms.get('right')
    # When reaching far forward, pinch the near edge to shorten the
    # approach and avoid extension limits at the bottom of the descent.
    long_reach = arm is not None and src[0]-arm.xyz[0] > .30
    if 'drawer' in text or long_reach:
        transfer(servo, src, dst, side=1, yaw=np.pi/2)
    else:
        transfer(servo, src, dst, side=side)
    return True
