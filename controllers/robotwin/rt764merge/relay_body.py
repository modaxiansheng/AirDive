"""Measure objects, free table area and gripper attitudes from one RGB-D frame and the public arm model.

Nothing here knows a task, an episode or a simulator state. All lengths are metres.
One rule covers every inclined grasp in this skill: the wrist is inclined only about the jaw axis, so both pads stay
parallel to the gripped faces and an object set down with the attitude it was grasped with stands as it stood before.
"""
from dataclasses import dataclass
import colorsys
import numpy as np
import cv2
from airdive.geometry import crop
from reach.kin import PAD, attitude
from reach.plan import Planner

WIDE = .078                 # widest object the jaws take: 90 mm travel less 6 mm on each side
LEANS = (0., .27, .54, .80, 1.05, 1.30)
_planner = None


def planner():
    global _planner
    if _planner is None:
        _planner = Planner()
    return _planner


@dataclass
class Body:
    """An upright prism around the seen points: footprint rectangle times height."""
    xy: np.ndarray
    yaw: float              # direction of the long side
    size: np.ndarray        # long, short
    height: float
    box: tuple              # 0-1000 image box
    rgb: np.ndarray
    points: np.ndarray
    cut: bool = False       # touches the upper image edge, the real top may be higher
    mask: np.ndarray = None
    round: bool = False

    def axes(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, s], [-s, c]])

    def shell(self, grow=0.):
        """Surface samples of the prism relative to (xy, support)."""
        a, b = self.size/2+grow
        h = self.height+(.03 if self.cut else 0.)
        u, v, w = np.meshgrid(np.linspace(-a, a, max(3, int(a/.008))), np.linspace(-b, b, max(3, int(b/.008))),
                              np.linspace(0, h, max(3, int(h/.012))), indexing="ij")
        p = np.stack([u, v, w], -1).reshape(-1, 3)
        edge = (abs(abs(p[:, 0])-a) < 1e-9) | (abs(abs(p[:, 1])-b) < 1e-9) | (abs(p[:, 2]-h) < 1e-9)
        p = p[edge]
        return np.c_[p[:, :2] @ self.axes(), p[:, 2]]


def cloud(obs):
    return crop(obs.camera, (0, 0, 1000, 1000))


def robot_mask(obs, pts):
    """True for points that belong to the visible robot. A hand at home is matched link by link."""
    P = planner()
    hit = np.zeros(pts.shape[:-1], bool)
    for h, arm in obs.arms.items():
        hand = P.robot.hands[h]
        if np.linalg.norm(arm.xyz-hand.home) < .03:
            balls = hand.balls(*hand.frames(np.zeros((1, 6))))[0]
            use = balls[:, 2]-hand.ball_r < 1.3
            for c, r in zip(balls[use], hand.ball_r[use]):
                hit |= np.linalg.norm(pts-c, axis=-1) < r+.030
        hit |= np.linalg.norm(pts-arm.xyz, axis=-1) < (.05 if np.linalg.norm(arm.xyz-hand.home) < .03 else .13)
    return hit


def outline(points, low, high):
    """Footprint rectangle. Side faces are fitted to the rectangle's edges, which also works when two faces only are seen."""
    xy = points[:, :2].astype("float32")
    z = points[:, 2]
    side = xy[(z > low+.012) & (z < high-.012)]
    if high-low > .06 and len(side) > 60:
        best = None
        q = side if len(side) < 900 else side[::len(side)//900+1]
        for th in np.deg2rad(np.arange(0, 90, 1.)):
            R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
            u = q @ R.T
            lo, hi = np.quantile(u, [.01, .99], axis=0)
            d = np.minimum(abs(u-lo), abs(u-hi)).min(1)
            cost = float(np.minimum(d, .012).mean())
            if best is None or cost < best[0]:
                best = cost, th, R
        _, th, R = best
        u = xy @ R.T
        lo, hi = np.quantile(u, [.005, .995], axis=0)
        centre, size = R.T @ ((lo+hi)/2), hi-lo
    else:
        (centre, size, ang) = cv2.minAreaRect(np.ascontiguousarray(xy))
        th, centre, size = np.deg2rad(ang), np.asarray(centre, float), np.asarray(size, float)
    if size[0] < size[1]:
        th, size = th+np.pi/2, size[::-1]
    return np.asarray(centre, float), float(np.angle(np.exp(2j*th))/2), np.asarray(size, float)


def circle(points, table, height):
    """Upright round body, or None. Bottles have a waist, so the wall is fitted in thin bands and the centres have to agree."""
    if height < .10:
        return None
    z, good = points[:, 2]-table, []
    for low in (.1, .2, .3, .4, .5):
        p = points[(z > low*height) & (z < (low+.15)*height), :2]
        if len(p) < 40:
            continue
        v = np.linalg.lstsq(np.c_[2*p, np.ones(len(p))], (p*p).sum(1), rcond=None)[0]
        d = np.linalg.norm(p-v[:2], axis=1)
        r = float(np.median(d))
        # A flat face fits only a huge circle, a box corner leaves large residuals.
        if .012 < r < .06 and np.quantile(abs(d-r), .85) < .003:
            good.append((*v[:2], r))
    if len(good) < 3:
        return None
    good = np.array(good)
    c = np.median(good[:, :2], axis=0)
    return (c, float(good[:, 2].max())) if np.linalg.norm(good[:, :2]-c, axis=1).max() < .005 else None


def bodies(obs, low=.004, top=.26, least=.008):
    """Objects separated by depth steps, so touching image regions at different distances stay apart."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    p, ok = cloud(obs)
    z = p[..., 2]-obs.table_z
    keep = ok & (z > low) & (z < top) & ~robot_mask(obs, p)
    h, w = keep.shape
    ids = np.full(h*w, -1, np.int32)
    valid = np.flatnonzero(keep)
    if len(valid) < 40:
        return []
    ids[valid] = np.arange(len(valid))
    ids = ids.reshape(h, w)
    A, B = [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = slice(0, h-dy), slice(max(-dx, 0), w-max(dx, 0))
        b = slice(dy, h), slice(max(dx, 0), w+min(dx, 0))
        o = keep[a] & keep[b]
        o &= np.linalg.norm(np.where(o[..., None], p[a]-p[b], 1.), axis=2) < .012
        A.append(ids[a][o]), B.append(ids[b][o])
    A, B = np.concatenate(A), np.concatenate(B)
    _, lab = connected_components(coo_matrix((np.ones(len(A), "u1"), (A, B)), shape=(len(valid),)*2), directed=False)
    out = []
    for k in np.flatnonzero(np.bincount(lab) >= 40):
        sel = valid[lab == k]
        pts = p.reshape(-1, 3)[sel]
        hi = float(np.quantile(pts[:, 2], .985))-obs.table_z
        if np.quantile(pts[:, 2], .03) > obs.table_z+.09 or hi < least:
            continue
        xy, yaw, size = outline(pts, obs.table_z, obs.table_z+hi)
        if hi > .06 and size[1] < min(.02, .45*size[0]):
            # One face seen only, so its depth is unknown: assume a square section behind it, seen from the camera.
            n = np.array([-np.sin(yaw), np.cos(yaw)])
            n *= np.sign(n @ (xy-obs.camera.T[:2, 3]))
            deep = min(float(size[0]), .07)
            xy, size = xy+n*(deep-size[1])/2, np.array([size[0], deep])
        ring = circle(pts, obs.table_z, hi)
        if ring:
            xy, yaw, size = np.asarray(ring[0]), 0., np.full(2, 2*ring[1])
        y, x = np.divmod(sel, w)
        mask = np.zeros(h*w, bool)
        mask[sel] = True
        out.append(Body(xy, yaw, size, hi, (x.min()*1000/w, y.min()*1000/h, (x.max()+1)*1000/w, (y.max()+1)*1000/h),
                        np.median(obs.camera.rgb.reshape(-1, 3)[sel], axis=0), pts, bool(y.min() <= 1), mask.reshape(h, w), ring is not None))
    return out


HUES = dict(red=(345, 15), orange=(15, 42), yellow=(42, 70), green=(70, 170), cyan=(170, 200), teal=(160, 200),
            blue=(200, 262), purple=(262, 315), pink=(300, 350))


def coloured(rgb, name):
    h, s, v = colorsys.rgb_to_hsv(*(np.clip(np.asarray(rgb, float), 0, 255)/255))
    lo, hi = HUES[name]
    h *= 360
    return s > .35 and v > .12 and (lo <= h <= hi if lo < hi else h >= lo or h <= hi)


def inside(box, part):
    """Share of the part's image box covered by box, and the other way round."""
    a, b = np.asarray(box, float), np.asarray(part, float)
    i = np.prod(np.maximum(0., np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])))
    return i/max(1e-9, np.prod(b[2:]-b[:2])), i/max(1e-9, np.prod(a[2:]-a[:2]))


def flats(obs, need):
    """Thin, one-coloured, nearly square patches that a footprint of side `need` fits on."""
    out = []
    for b in bodies(obs, .003, .03, .004):      # some pads are only 6 mm high
        a, c = b.size
        if b.height > .025 or c < need+.012 or a > .24 or a > 1.45*c or b.cut:
            continue
        px = obs.camera.rgb[b.mask].astype(float)
        if len(b.points) < 120 or np.quantile(abs(px-np.median(px, 0)).max(1), .8) > 38:
            continue
        if np.ptp(np.quantile(b.points[:, 2], [.15, .95])) > .004:
            continue                        # not a flat upper face
        out.append(b)
    return out


# -- grasp attitudes --------------------------------------------------------------------------------------------

def grips(body, hand, current=None, leans=None):
    """Attitudes whose jaws close across a side of the prism, each with the pinch height above the support.

    The wrist, the finger bases and the wrist camera must stay outside the prism (robot collision spheres).
    """
    P = planner()
    arm = P.robot.hands[hand]
    use = np.array([i >= 4 and not l.endswith(("7", "8")) for i, l in zip(arm.ball_i, arm.links)])
    skin = body.shell()
    h = body.height
    if h < .07:                             # lying or low: the depth the base program holds such objects with
        depths = [h-max(.012, h-min(.037, h*.52))]
    else:
        depths = [.050, .040, .030, .022]+[d for d in (.07, .10) if d < .6*h]
    rows = []
    if body.round:                          # any jaw direction, held on the wall below the shoulder
        jaws = [np.array([np.cos(a), np.sin(a)]) for a in np.arange(8)*np.pi/8] if body.size[0] <= WIDE else []
        depths = [h*f for f in (.5, .6, .4)]
    else:
        jaws = [body.axes()[k] for k in (1, 0) if body.size[k] <= WIDE and not (k == 0 and body.size[0] > 1.6*body.size[1])]
    for jaw in jaws:
        yaw0 = float(np.arctan2(jaw[1], jaw[0])-np.pi/2)
        yaw = float(np.angle(np.exp(2j*yaw0))/2)
        half = P.half(hand, yaw, current)
        for lean in leans or LEANS+((np.pi/2,) if body.round else ()):
            for az in ((yaw,) if not lean else (yaw, yaw+np.pi)):
                R = attitude(yaw+np.pi*half, lean, az)
                rows.append((yaw, half, lean, az, R))
    out = []
    six = use & (arm.ball_i == 6)
    for yaw, half, lean, az, R in rows:
        c = (arm.ball_c[six]-np.array([PAD, 0., 0.])) @ R.T
        r = arm.ball_r[six]
        for d in sorted(depths, reverse=True):
            pinch = h-d
            if pinch < .011:
                continue
            q = c+[0., 0., pinch]
            gap = (np.linalg.norm(skin[:, None]-q[None], axis=2)-r).min()
            if gap > .006:
                out.append((yaw, half, lean, float(az), float(pinch), R))
                break                       # deepest grip that keeps the palm off the object
    return out


def feasible(hand, points, rots):
    P = planner()
    return P.check(hand, np.asarray(points, float), np.asarray(rots, float))[1].any(1)
