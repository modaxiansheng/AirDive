"""Containers and image edges (fix 3) on top of rt758merge. Import, then call install() once before the episode.

Every base decision is tried first. The code below runs only where the base refuses without having moved, so a start that
the base can plan keeps its commands. The one exception is a pan, see pan_grip: in the stored run the base refused all ten pan starts at the first image or stopped there.
Inputs: RGB-D, calibration, robot state, instruction text and the answers of the frozen model. Nothing from the simulator.

Parts
  boxes      a model box that runs past the image is cut at the edge (only on the three routes of this module)
  Vessel     footprint of a container without its handle, inscribed-circle centre, completion of the side behind the edge
  sequence   compose559 'deposit': container, slot, second item after the hand has left, pan held by its handle
  relation   rel752: source or reference may touch the image edge
  tray       two food items on one tray: edge, missing or repeated model answers
"""
from contextlib import contextmanager
from dataclasses import asdict, replace
from time import perf_counter
import os
import cv2
import numpy as np
from airdive import qwen
from airdive.geometry import crop
from airdive.planner import PlanningError, Stream, check_box
from scripts import motion_eval, twin_table as table, twin_eval as twin
import compose559 as c

PAN_UP = .05           # m, a pan is held this far above the table while it is filled
STEP = .004            # m, map cell. One pixel is 3.6 mm across the table at the head camera distance
PAN_FAR = .02          # m past the pan centre, away from the handle. Task constant: the public object files put the cooking point of the
                       # four pans 1.6 to 3.5 cm there. It also keeps the two hands apart. 0 aims at the centre
HANDLE = .02           # m, half width. Anything narrower than 4 cm on a container is a handle: it fits into the jaws
SEEN = 1/3             # share of a model box that must lie inside the image
PULL = 4.               # per m: one more cm of hidden container must explain 4% more of the visible rim. Set on drawn shapes, not on starts
JAW = .07              # m, widest item the base picks up comfortably (jaws open to 9 cm)
TALL = .15             # m above the table. The resting hands hang higher than this, every item and container here is lower
GAP = .005             # m, half gap between two items side by side in one container: 1 cm, twice the placing tolerance
HANDS = ('left', 'right')


def need(ok, why):
    if not ok: raise PlanningError(why)
def num(v): return np.round(np.asarray(v, float), 4).tolist()


# ---------------------------------------------------------------- model boxes
class _Cut: on = False; log = []
_boxes = qwen.boxes


@contextmanager
def cutting(log=None):
    """Inside this block a model box may cross the image edge. Other skills can use it around planner.predict."""
    old = _Cut.on, _Cut.log
    _Cut.on, _Cut.log = True, log if log is not None else []
    try: yield _Cut.log
    finally: _Cut.on, _Cut.log = old


def cut(v, width, height):
    x, y, u, w = v
    q = [min(max(x, 0), width), min(max(y, 0), height), min(max(u, 0), width), min(max(w, 0), height)]
    whole = max(0, u-x)*max(0, w-y)
    if q == list(v) or not whole or (q[2]-q[0])*(q[3]-q[1]) < SEEN*whole: return list(v)
    return q


def boxes(text, width, height):
    if not _Cut.on:
        yield from _boxes(text, width, height); return
    for m in qwen.BOX.finditer(text):
        v = [int(i) for i in m.groups()]; q = cut(v, width, height)
        if q != v and v not in _Cut.log: _Cut.log.append(v)
        yield check_box([round(1000*a/b) for a, b in zip(q, (width, height)*2)])


# ---------------------------------------------------------------- shapes at the image edge
def sides(box): return [n for n, v in zip(('left', 'top', 'right', 'bottom'), (box[0], box[1], 1000-box[2], 1000-box[3])) if v <= 1]


def seen(obs, xyz):
    """Which world points project into the image."""
    cam = obs.camera; h, w = cam.depth.shape
    q = (np.asarray(xyz, float)-cam.T[:3, 3]) @ cam.T[:3, :3] @ cam.K.T
    uv = q[..., :2]/np.maximum(q[..., 2:], 1e-9)
    return (q[..., 2] > 0) & (uv[..., 0] >= 0) & (uv[..., 0] <= w-1) & (uv[..., 1] >= 0) & (uv[..., 1] <= h-1)


def filled(obs, part):
    """World points of the region with its holes: thin floors are lower than the table mask, and a rim cut by the image is an open arc."""
    cam = obs.camera; h, w = cam.depth.shape
    q = (part.points-cam.T[:3, 3]) @ cam.T[:3, :3] @ cam.K.T; uv = np.rint(q[:, :2]/q[:, 2:]).astype(int)
    m = np.zeros((h, w), 'uint8'); m[np.clip(uv[:, 1], 0, h-1), np.clip(uv[:, 0], 0, w-1)] = 1
    for n in sides(part.box):
        line = dict(left=m[:, 0], right=m[:, -1], top=m[0], bottom=m[-1])[n]; on = np.flatnonzero(line)
        if len(on): line[on[0]:on[-1]+1] = 1
    hull, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(m, hull, -1, 1, -1)
    cloud, ok = crop(cam, (0, 0, 1000, 1000))
    return cloud[(m > 0) & ok]


def rect(xy):
    centre, span, angle = cv2.minAreaRect(np.ascontiguousarray(xy, dtype='float32'))
    yaw = np.deg2rad(angle)-(np.pi/2 if span[0] < span[1] else 0.)
    return np.array(centre, float), np.sort(np.array(span, float)), float((yaw+np.pi/2) % np.pi-np.pi/2)


def whole(obs, p):
    """A small item cut by one image edge. It is taken to be as wide as it is long, but not wider than the
    jaws can hold, and symmetric about its centre.
    Returns the item with completed centre, size and yaw, or the same item if nothing is cut."""
    cutby = sides(p.box)
    if not cutby or p.points is None: return p
    if len(cutby) > 1: return None
    xy = p.points[:, :2]; lo, hi = np.quantile(xy, [.005, .995], axis=0); ext = hi-lo
    axis = 0 if cutby[0] in ('left', 'right') else 1
    missing = min(ext[1-axis], max(JAW, ext[axis]))-ext[axis]
    if missing <= STEP: return p
    if ext[axis] < ext[1-axis]/3: return None                  # less than a third in view: the centre is a guess
    centre = (lo+hi)/2; centre[axis] += missing/2*(-1 if cutby[0] in ('left', 'bottom') else 1)
    _, size, yaw = rect(np.vstack((xy, 2*centre-xy)))
    return replace(p, xy=centre, cap=.5*(p.cap+centre), size=size, yaw=yaw)


class Vessel:
    """Container measured from its own depth points, seen from above."""
    def __init__(s, obs, part):
        pts = filled(obs, part); s.part = part; s.cut = sides(part.box)
        pad = .12 if s.cut else .03
        lo = pts[:, :2].min(0)-pad; n = np.ceil((np.ptp(pts[:, :2], axis=0)+2*pad)/STEP).astype(int)+1
        idx = np.rint((pts[:, :2]-lo)/STEP).astype(int)
        m = np.zeros((n[1], n[0]), 'uint8'); m[idx[:, 1], idx[:, 0]] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), 'uint8'))
        hull, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        m[:] = 0; cv2.drawContours(m, [max(hull, key=cv2.contourArea)], -1, 1, -1)
        d = cv2.distanceTransform(m, cv2.DIST_L2, 5)*STEP
        # Take the handle off: open the footprint with a disc wider than any handle.
        core = (d > HANDLE).astype('uint8'); need(core.any(), 'container too small')
        k, lab, st, _ = cv2.connectedComponentsWithStats(core)
        core = (lab == 1+int(st[1:, cv2.CC_STAT_AREA].argmax())).astype('uint8')
        body = (cv2.distanceTransform(1-core, cv2.DIST_L2, 5)*STEP <= HANDLE).astype('uint8') & m
        world = lambda yx: lo+np.asarray(yx, float)[..., ::-1]*STEP
        d = cv2.distanceTransform(body, cv2.DIST_L2, 5)*STEP
        s.radius = float(d.max()); ridge = np.argwhere(d >= s.radius-STEP)
        s.centre = world(ridge.mean(0)); s.shift = 0.
        inside = body[idx[:, 1], idx[:, 0]] > 0
        s.body = pts[inside]; s.rest = pts[~inside]
        s.height = float(np.quantile(s.body[:, 2], .985)-obs.table_z)
        edge = np.argwhere(body & (cv2.erode(body, np.ones((3, 3), 'uint8')) == 0))
        s.wall = world(edge)
        if s.cut: s._complete(obs, body, edge, lo, world)
        near = s.wall if not s.cut else np.vstack((s.wall, 2*s.centre-s.wall))
        _, s.size, s.yaw = rect(near)
        s.axis = np.array([np.cos(s.yaw), np.sin(s.yaw)])      # long side
        s.handle = s._handle(obs)
        z = s.body[:, 2]-obs.table_z; r = np.linalg.norm(s.body[:, :2]-s.centre, axis=1)
        s.floor = float(np.median(z[r < .6*s.radius])) if (r < .6*s.radius).sum() > 20 else np.inf
        s.hollow = s.floor < s.height-.012

    def _complete(s, obs, body, edge, lo, world):
        """The part behind the image edge: a rim is symmetric about its centre. A centre is good if every visible wall
        cell, turned by half a turn, meets a visible wall cell or falls outside the image. Nearest such centre wins."""
        h, w = body.shape; yy, xx = np.indices((h, w))
        cells = np.concatenate((world(np.stack((yy, xx), -1)), np.full((h, w, 1), obs.table_z+s.height)), -1)
        out = ~seen(obs, cells)
        rim = [e for e in edge if not out[max(0, e[0]-2):e[0]+3, max(0, e[1]-2):e[1]+3].any()]
        if len(rim) < 20 or len(edge)-len(rim) < .03*len(edge): return   # only the handle leaves the image
        rim = np.array(rim); s.wall = world(rim)
        far = np.ones((h, w), 'uint8'); far[rim[:, 0], rim[:, 1]] = 0
        far = cv2.distanceTransform(far, cv2.DIST_L2, 5)
        base = (s.centre-lo)[::-1]/STEP; best = None; reach = int(s.radius/STEP)
        for dy in range(-reach, reach+1):
            for dx in range(-reach, reach+1):
                q = np.rint(2*(base+(dy, dx))-rim).astype(int)
                off = (q < 0).any(1) | (q[:, 0] >= h) | (q[:, 1] >= w)
                g = np.where(off[:, None], 0, q)
                hidden = off | out[g[:, 0], g[:, 1]]
                met = ~hidden & (far[g[:, 0], g[:, 1]] <= 1.6)
                bad = 1-(met | hidden).mean()
                if met.mean() < .15: continue
                key = bad+PULL*np.hypot(dy, dx)*STEP
                if best is None or key < best[0]: best = key, (dy, dx), bad
        if best is None: return
        centre = world(base+best[1]); s.shift = float(np.linalg.norm(centre-s.centre)); s.centre = centre

    def _handle(s, obs):
        """Grip point on the handle and its direction away from the container."""
        v = s.rest[:, :2]-s.centre; r = np.linalg.norm(v, axis=1); far = r > s.radius+.015
        if far.sum() < 15: return None
        # Pans may also carry a small loop on the other side: follow the point farthest from the rim.
        u = v[int(np.argmax(r))]/r.max(); along = v @ u; side = v @ np.array([-u[1], u[0]])
        keep = far & (along > 0) & (abs(side) < .04)
        if keep.sum() < 15: return None
        lo, hi = np.quantile(along[keep], [.02, .98])
        if hi-lo < .035: return None
        at = min(max(lo+.03, .5*(lo+hi)), hi-.012)             # fingers are about 2 cm wide: stay clear of rim and tip
        spot = keep & (abs(along-at) < .012)
        if spot.sum() < 5: return None
        # Local direction from the points themselves: handles are often not aimed at the pan centre.
        q = s.rest[keep][:, :2]; _, e = np.linalg.eigh(np.cov(q.T)); axis = e[:, -1]*np.sign(e[:, -1] @ u)
        across = np.array([-axis[1], axis[0]]); mid = s.rest[spot]
        t = mid[:, :2] @ across; width = float(np.ptp(np.quantile(t, [.03, .97])))
        if width > .06: return None
        xy = mid[:, :2].mean(0); xy = xy+across*(np.quantile(t, [.03, .97]).mean()-xy @ across)
        return dict(xy=xy, axis=axis, width=width, top=float(np.quantile(mid[:, 2], .9)-obs.table_z))

    def slots(s, item, count):
        """One item: the centre. Two: side by side along the longer side, or both at the centre if that does not fit."""
        if count == 1: return [s.centre.copy()]
        half = max(item.size)/2 if max(item.size) <= 1.45*min(item.size) else np.linalg.norm(item.size)/2
        half += GAP
        for axis, span in ((s.axis, s.size[1]), (np.array([-s.axis[1], s.axis[0]]), s.size[0])):
            if span/2-half < half: continue
            # Towards a cut side neither the wall nor the free floor has been seen, so no slot is put there.
            towards = max([abs(axis[0 if n in ('left', 'right') else 1]) for n in s.cut], default=0.)
            if towards < .5: return [s.centre+half*axis, s.centre-half*axis]
        return [s.centre.copy(), s.centre.copy()]

    def note(s):
        return dict(centre=num(s.centre), size=num(s.size), yaw=num(s.yaw), rim=num(s.height), floor=num(min(s.floor, 9.)), hollow=bool(s.hollow),
                    edge=s.cut, completed_m=num(s.shift), radius=num(s.radius), handle=None if s.handle is None else num(s.handle['xy']))


def vessels(obs, parts):
    out = []
    for p in parts:
        if p.points is None or not ((.06 if sides(p.box) else .095) <= p.size[0] <= .36 and p.size[1] <= .47 and .018 < p.height < .215): continue
        try: v = Vessel(obs, p)
        except (PlanningError, cv2.error): continue
        if v.hollow and v.radius > .045: out.append(v)
    return out


def container(obs, found, box, target):
    """The model box if it lies on an open container. Otherwise the open container of the named kind nearest to both hands."""
    need(found, 'no open container in view')
    score = [twin.overlap(v.part.box, box) for v in found]
    if max(score) > .22: return found[int(np.argmax(score))]
    middle = np.mean([a.xyz[:2] for a in obs.arms.values()], axis=0)
    wrong = lambda v: (v.handle is None) == (target == 'skillet')
    return min(found, key=lambda v: (wrong(v), np.linalg.norm(v.centre-middle)))


# ---------------------------------------------------------------- small items
def warm(p):
    """Share of agreement with the colour of baked bread: yellow to brown and saturated. Used to rank, never to refuse."""
    hue, sat, _ = cv2.cvtColor(np.uint8([[p.color]]), cv2.COLOR_RGB2HSV)[0, 0].astype(float)
    return float(np.clip(1-abs(hue-18)/18, 0, 1)*np.clip(sat/100, 0, 1))


def items(obs, noun, parts, vessel, skip=()):
    out = []
    for p in parts:
        q = whole(obs, p)
        if q is None or q.points is None: continue
        if vessel is not None and np.linalg.norm(q.xy-vessel.centre) < vessel.radius+.03: continue
        if any(np.linalg.norm(q.xy-s) < .045 for s in skip): continue
        if c.candidate(replace(q, box=(10, 10, 20, 20)), noun): out.append(q)      # same size limits, without its edge test
    return out


def pick(cands, box, noun):
    """Model box first, then shape and, for bread, colour. A boxed thing that is not bread-coloured gives way to one that is."""
    need(cands, 'no item of this kind in view')
    score = [twin.overlap(p.box, box) for p in cands]; boxed = cands[int(np.argmax(score))] if max(score) > .22 else None
    if noun != 'bread': return boxed or max(cands, key=lambda p: float(p.size[0]/max(p.size[1], 1e-6)))
    best = max(cands, key=warm)
    return best if boxed is None or warm(best) > .4 and warm(boxed) < .5*warm(best) else boxed


# ---------------------------------------------------------------- arms
def geometry():
    if 'RTROOT' not in os.environ: os.environ['RTROOT'] = os.environ['ROBOTWIN_ROOT']
    import prepare
    global _geometry
    if _geometry is None: _geometry = prepare.geometry()
    return _geometry
_geometry = None


def reaches(obs, hand, xyz, yaw, tilts=(0., .27, .54)):
    """A pose that Feedback.move can take: upright, or inclined by .27 or .54 rad the way it does after a stall."""
    g = geometry()
    import reach620
    t = reach620.Target(np.asarray(xyz, float), float(yaw)); o = obs.arms[hand].xyz
    az = float(np.arctan2(xyz[1]-o[1], xyz[0]-o[0]))
    for tilt in tilts:
        a = g.verify(hand, t, tilt, az if tilt else 0.)
        if a and any(m is not None and m > .002 for m in a['margins']): return True
    return False


def path(obs, src, pose, goal, height, clear):
    _, high, yaw, pinch = pose; z = obs.table_z; xy = high[:2]; end = goal+xy-src.xy
    return [high, np.r_[xy, z+pinch], np.r_[xy, z+clear], np.r_[end, z+clear], np.r_[end, z+height+pinch+.005], np.r_[end, z+clear+.012]]


def assign(obs, noun, src, goal, height, named, avoid):
    """Hand and carrying height. The base height is kept when the arm model accepts it."""
    _, high, yaw, pinch = table.grasp(obs, noun, src, None)
    usual = max(.10, pinch+height+.037, pinch+src.height+.025); low = max(.06, pinch+height+.015)
    best = None
    for hand in HANDS:
        away = np.linalg.norm(obs.arms[hand].xyz[:2]-src.xy)
        for k, clear in enumerate((usual, low)):
            miss = sum(not reaches(obs, hand, q, yaw) for q in path(obs, src, (hand, high, yaw, pinch), goal, height, clear))
            # The hand named in the sentence, unless the arm model rejects its path and accepts the other one.
            key = (miss if named is None else miss > 0, named not in (None, hand), miss, hand == avoid, k, away)
            if best is None or key < best[0]: best = key, (hand, high, yaw, pinch), clear
    return best[1], best[2], best[0][2]


def carry(obs, servo, src, pose, goal, height, clear):
    """twin_table.transfer with the carrying height as an argument."""
    arm, high, yaw, _ = pose; way = path(obs, src, pose, goal, height, clear)
    servo.move(arm, way[1], 1., yaw, 'lower', tolerance=.004)
    servo.move(arm, way[1], 0., yaw, 'grasp', dwell=3)
    servo.move(arm, way[2], 0., yaw, 'lift')
    if servo.done: return
    need(servo.env.proprio()[arm].opening >= .025, 'empty lift')
    servo.move(arm, way[3], 0., yaw, 'transport')
    servo.move(arm, way[4], 0., yaw, 'place', tolerance=.005)
    servo.move(arm, way[4], 1., yaw, 'release', dwell=3)
    servo.move(arm, way[5], 1., yaw, 'retract')


def aside(servo, home):
    """Both hands back above their own side, so that the camera sees the table. A stall here is no reason to stop."""
    for hand in HANDS:
        if servo.done: return
        if np.linalg.norm(servo.env.proprio()[hand].xyz-home[hand]) < .02: continue
        try: servo.move(hand, home[hand], 1., 0., 'aside')
        except PlanningError: pass


def pan_grip(obs, noun, src, vessel, named):
    """A pan counts as filled when it is held above the table with the food in it, and it stands on the far side from the food.
    So one hand raises the pan by its handle and brings it towards the middle, and the other hand puts the food in.
    pan_grip needs no search, so the first motion does not wait for one."""
    z = obs.table_z; near = min(HANDS, key=lambda a: np.linalg.norm(obs.arms[a].xyz[:2]-src.xy))
    busy = named if named and reaches(obs, named, np.r_[src.xy, z+.03], 0.) else near; hand = next(a for a in HANDS if a != busy)
    h = vessel.handle
    if h is not None:
        across = np.array([-h['axis'][1], h['axis'][0]]); grip = np.r_[h['xy'], z+max(.009, h['top']-.008)]; away = -h['axis']
    else:
        # Handle behind the image edge: hold the wall on the side of the free hand, as the base does with bowls.
        across = (obs.arms[hand].xyz-obs.arms[busy].xyz)[:2]; across = across/np.linalg.norm(across); away = np.zeros(2)
        grip = np.r_[vessel.centre+across*(vessel.radius-.004), z+max(.014, vessel.height-.018)]
    yaw = float((np.arctan2(across[1], across[0])) % np.pi-np.pi/2)
    _, high, byaw, pinch = table.grasp(obs, noun, src, None); height = PAN_UP+vessel.height
    return dict(hand=hand, busy=busy, yaw=yaw, grip=grip, shift=np.r_[0., 0., PAN_UP], pose=(busy, high, byaw, pinch), by='wall' if h is None else 'handle',
                height=height, clear=pinch+height+.02, beyond=PAN_FAR*away, goal=vessel.centre+PAN_FAR*away, miss=-1)


def pan_place(obs, src, vessel, r):
    """The nearest pan position that the arm model accepts for both hands."""
    cloud, ok = crop(obs.camera, (0, 0, 1000, 1000)); pts = cloud[ok & (cloud[..., 2] > obs.table_z+PAN_UP-.005)]
    apart = lambda q: np.linalg.norm(pts[:, :2]-q, axis=1)
    pts = pts[(apart(vessel.centre) > vessel.radius+.02) & (apart(src.xy) > max(src.size)) & (apart(r['grip'][:2]) > .06)]
    places = sorted([vessel.centre]+[np.array([x, y]) for x in np.arange(-.20, .201, .04) for y in (-.16, -.12, -.08, -.04, 0.)],
                    key=lambda q: np.linalg.norm(q-vessel.centre))
    best = 99
    for q in places:
        shift = np.r_[q-vessel.centre, PAN_UP]; way = path(obs, src, r['pose'], q+r['beyond'], r['height'], r['clear'])
        if np.linalg.norm(way[4]-r['grip']-shift) < .125: continue            # the base refuses hands closer than .115 m
        if np.linalg.norm(q-vessel.centre) > .01 and (apart(q) < vessel.radius).sum() > 9: continue
        miss = 0
        for hand, w, yaw, tilts in ((r['hand'], r['grip']+shift, r['yaw'], (0.,)), *((r['busy'], w, r['pose'][2], (0., .27, .54)) for w in way[3:])):
            miss += not reaches(obs, hand, w, yaw, tilts)
            if miss >= best: break
        if miss < best: best = miss; r.update(miss=miss, shift=shift, goal=q+r['beyond'])
        if not miss: break


def raise_pan(obs, servo, src, vessel, r):
    """Contact with a handle has not been tried in a simulator."""
    hand, yaw = r['hand'], r['yaw']
    servo.move(hand, r['grip']+[0, 0, .08], 1., yaw, 'handle approach')
    if servo.done: return
    pan_place(obs, src, vessel, r)
    servo.move(hand, r['grip'], 1., yaw, 'lower', tolerance=.004)
    servo.move(hand, r['grip'], 0., yaw, 'grasp', dwell=3)
    servo.move(hand, r['grip']+[0, 0, PAN_UP], 0., yaw, 'lift')
    if servo.done: return
    need(servo.env.proprio()[hand].opening >= .02, 'handle not held')
    if np.linalg.norm(r['shift'][:2]) > .005: servo.move(hand, r['grip']+r['shift'], 0., yaw, 'pan transport')


# ---------------------------------------------------------------- compose559 deposit
def first_view(obs):
    """All regions on the table without the hands, and the open containers among them."""
    cloud, ok = crop(obs.camera, (0, 0, 1000, 1000)); z = cloud[..., 2]-obs.table_z
    parts = list(table.components(cloud, obs.camera.rgb, ok & (z > .0025) & (z < TALL), obs.table_z))
    return parts, vessels(obs, parts)


def reread(planner, obs, text):
    """The client drops an answer that gives one box to both names. The container is still in it."""
    h, w = obs.camera.rgb.shape[:2]; k = getattr(planner, 'size', 448)/max(h, w)
    with cutting():
        try: found = list(qwen.boxes(text or '', *(max(28, round(v*k/28)*28) for v in (w, h))))
        except PlanningError: return None
    return qwen.Plan('pick', found[0], found[1]) if len(found) == 2 else None


def plan(obs, recipe, i, visual, memory, note):
    """Source, container and goal for item i after the base has refused."""
    noun = recipe.items[i]; named = recipe.arms[0] if recipe.arms else None
    sbox, tbox = (visual.source, visual.destination) if visual is not None else (None, None)
    if twin.overlap(sbox, tbox) > .6:                          # one box for two names: keep it for the container only
        note['repeated_box'] = True; sbox = None
    parts, found = first_view(obs)
    if memory is None: v = container(obs, found, tbox, recipe.target); moved = np.zeros(2)
    else:
        # The filled container was measured while empty. Only a shift is taken from the new image.
        v = memory['vessel']; moved = np.zeros(2)
        same = [q for q in found if np.linalg.norm(q.centre-v.centre) < .06 and np.abs(q.size-v.size).max() < .02]
        if len(same) == 1 and np.linalg.norm(same[0].centre-v.centre) > .012: moved = same[0].centre-v.centre
    left = items(obs, noun, parts, v, () if memory is None else (memory['source'],))
    if memory is not None:
        known = [p for p in left if any(np.linalg.norm(p.xy-q) < .03 for q in memory['others'])]
        left = known or left
    p = pick(left, sbox, noun)
    if memory is None: goals = v.slots(p, len(recipe.items)); goals.sort(key=lambda g: np.linalg.norm(g-p.xy)); goal = goals[0]
    else: goal = max(v.slots(p, len(recipe.items)), key=lambda g: np.linalg.norm(g-memory['goal']))+moved
    drop = v.height
    if memory is not None and np.linalg.norm(goal-memory['goal']) < max(p.size): drop = max(drop, v.floor+memory['height'])
    if recipe.target == 'skillet': pose, clear, miss = table.grasp(obs, noun, p, None), 0., -1
    else: pose, clear, miss = assign(obs, noun, p, goal, drop, named, memory['arm'] if memory is not None and recipe.separate else None)
    note.update(container=v.note(), candidates=len(left), containers=len(found), moved=num(moved), model_box_on_source=num(twin.overlap(sbox, p.box)),
                model_box_on_container=num(twin.overlap(tbox, v.part.box)), clear=num(clear), waypoints_outside_arm_model=miss)
    others = [q.xy for q in left if q is not p]
    return dict(vessel=v, source=p.xy, goal=goal, arm=pose[0], height=p.height, others=others), p, pose, drop, clear


def remember(obs, recipe, info):
    """After a base transfer: the same memory, measured on the image the base used."""
    parts, found = first_view(obs); src, goal = np.array(info['source']), np.array(info['goal'])
    # The base already chose this container. Take the measured one under it.
    v = min(found, key=lambda q: np.linalg.norm(q.centre-info['receiver'])) if found else None
    if v is None or np.linalg.norm(v.centre-info['receiver']) > .06: return None
    all_ = items(obs, recipe.items[0], parts, v)
    return dict(vessel=v, source=src, goal=goal, arm=info['arm'], height=info['source_height'], others=[q.xy for q in all_ if np.linalg.norm(q.xy-src) > .045])


def ask(planner, obs, query, note):
    tr = Stream(); log = []
    with cutting(log): v = twin.ground(planner, obs, query, tr)
    note.update(text=tr.text, total_ms=tr.total_ms, cut=log)
    return v or reread(planner, obs, tr.text)


def deposit(env, obs, planner, mode, max_plans, save_frame, recipe):
    """compose559.sequence for 'deposit'. Same calls and same order as the base until the base refuses."""
    tracked = motion_eval.Measured(env, obs.arms); servo = twin.Feedback(tracked)
    home = {k: a.xyz.copy() for k, a in obs.arms.items()}
    plans = []; prev = memory = None
    need(len(recipe.items) <= max_plans, 'insufficient plan budget')
    for i, noun in enumerate(recipe.items):
        if servo.done: break
        if i: obs = env.observe()
        if save_frame: save_frame(i, obs)
        entry = dict(instruction=obs.instruction, at_step=env.steps); trace = Stream(); note = {}
        try:
            query = c.binding.requests(obs.instruction, recipe)[i]; entry['query'] = query
            log = []; visual = None
            # After a fallback transfer the hand first leaves; the question then waits for the clear view.
            if not i or prev is not None:
                with cutting(log): visual = twin.ground(planner, obs, query, trace)
            if log: note['cut'] = list(log)
            mark = len(servo.log), env.steps; info = None
            try:
                need(i == 0 or prev is not None, 'first item placed by the fallback')
                need(visual is not None and visual.source is not None, 'no model grounding')
                need(visual.destination is not None, 'no receiver grounding')
                need(recipe.target != 'skillet', 'a pan has to be held')
                info = prev = c.execute(obs, servo, recipe, entry, i, visual, prev)
                if len(recipe.items) > 1 and i == 0 and not servo.done:
                    try: memory = remember(obs, recipe, info)
                    except (PlanningError, cv2.error, ValueError) as ex: note['memory'] = str(ex)
                arm = None if info is None else info['arm']
            except PlanningError as refusal:
                if (len(servo.log), env.steps) != mark or servo.done or (i and memory is None): raise
                note['base_refused'] = str(refusal); view = obs; visual = visual or reread(planner, obs, trace.text)
                if i:
                    aside(servo, home)
                    if servo.done: break
                    view = env.observe()
                    if save_frame: save_frame(len(recipe.items)+i-1, view)
                    sure = [p for p in items(view, noun, first_view(view)[0], memory['vessel'], (memory['source'],))
                            if any(np.linalg.norm(p.xy-q) < .03 for q in memory['others'])]
                    if len(sure) != 1:                         # otherwise one known item is left and there is nothing to ask
                        note['asked_again'] = {}; visual = ask(planner, view, query, note['asked_again']) or visual
                    else: visual = None
                tick = perf_counter()
                kept, p, pose, drop, clear = plan(view, recipe, i, visual, memory, note)
                note['plan_ms'] = 1000*(perf_counter()-tick)
                arm = kept['arm']
                info = dict(source=num(p.xy), input_box=list(map(float, p.box)), source_height=float(p.height), arm=arm, goal=num(kept['goal']),
                            receiver=num(kept['vessel'].centre), drops_at=float(drop), grip=float(pose[3]), waypoints=[], clearance_z=float(pose[1][2]))
                entry.update(info); note['used'] = True
                pan = pan_grip(view, noun, p, kept['vessel'], recipe.arms[0] if recipe.arms else None) if recipe.target == 'skillet' else None
                if pan:
                    try: raise_pan(view, servo, p, kept['vessel'], pan)
                    finally: note['pan'] = {k: pan[k] if isinstance(pan[k], (str, int)) else num(pan[k]) for k in ('by', 'miss', 'hand', 'busy', 'yaw', 'grip', 'shift', 'goal')}
                    arm, pose = pan['busy'], pan['pose']; entry.update(arm=arm, goal=num(pan['goal']))
                if not servo.done: table.hover(servo, pose)
                if not servo.done:
                    if pan: carry(view, servo, p, pose, pan['goal'], pan['height'], pan['clear'])
                    else: carry(view, servo, p, pose, kept['goal'], drop, clear)
                if not servo.done:
                    need(servo.env.proprio()[arm].opening > .5, 'failed release')
                    table.hover(servo, pose)
                memory = kept; prev = None
        except PlanningError as ex:
            entry['rejected'] = str(ex); break
        finally:
            if note: entry['edges'] = note
            entry.update(asdict(trace)); entry['start_ms'] = 1000*(entry.pop('started')-tracked.start)
            plans.append(entry)
    from hashlib import sha256
    from pathlib import Path
    return dict(result=env.result(), steps=env.steps, budget=env.max_steps, seconds=perf_counter()-tracked.start,
        first_motion_ms=tracked.measurement['ms'] if tracked.measurement else None, motion=tracked.measurement,
        first_move_ms=servo.log[0]['start_ms'] if servo.log else None, moves=servo.log, plans=plans,
        terminal_hand_openings={k: float(v.opening) for k, v in env.proprio().items()},
        recovery_route=recipe.op, measurement_sha=sha256(Path(motion_eval.__file__).read_bytes()).hexdigest())


# ---------------------------------------------------------------- rel752: left of / right of
def bind_metric(original):
    def bound(frame, plan, roles, controller, log):
        """The base test, then the same test with objects that touch the image edge completed instead of refused."""
        try: return original(frame, plan, roles, controller, log)
        except PlanningError as ex:
            if str(ex) != 'region intersects border': raise
        import islands
        bank = []
        for prompt in (plan.source, plan.destination):
            for z in islands.components(frame, prompt):
                if not any(twin.overlap(z.box, r.box) > .82 and np.linalg.norm(z.xy-r.xy) < .005 for r in bank): bank.append(z)
        p, q, score = controller._resolve452(frame, bank, roles, plan)
        done = []
        for u, area in ((p, plan.source), (q, plan.destination)):
            need(twin.overlap(u.box, area) >= .35 and len(u.points) >= 60, 'weak object binding')
            need(np.isfinite(u.points).all(), 'invalid depth'); need(np.ptp(u.points[:, 2]) >= .005, 'unconfirmed body relief')
            done.append(whole(frame, u) or u)
        p, q = done
        need(p.size[0] < .088 and p.size[1] < .185, 'source too wide')
        log.update(edges=dict(source=sides(p.box), reference=sides(q.box)), source=num(p.xy), reference=num(q.xy))
        return p, q
    return bound


# ---------------------------------------------------------------- tray
def patches(view):
    """tray.components, but a region may touch the image edge."""
    import tray
    cloud, ok = crop(view.camera, (0, 0, 1000, 1000)); z = cloud[..., 2]-view.table_z; h, w = z.shape
    n, ids, st, _ = cv2.connectedComponentsWithStats((ok & (z > .0025) & (z < TALL)).astype('uint8')); out = []
    for k in range(1, n):
        u, v, dx, dy, count = st[k]
        if count < 60 or count > .42*h*w: continue
        keep = ids == k; pts = cloud[keep]; xy, size, yaw = rect(pts[:, :2])
        if size[0] < .018 or size[1] > .48: continue
        box = tuple((np.array([u, v, u+dx, v+dy])*1000./[w, h, w, h]).tolist())
        reg = table.Region(box, xy, xy, float(np.quantile(z[keep], .99)), size, yaw, 0., None, pts)
        if size[1] < .13: reg = whole(view, reg) or reg         # small items only: a tray is not square
        out.append(tray.Patch(box, np.asarray(reg.xy, float), float(reg.yaw), float(reg.size[0]), float(reg.size[1]), reg.height, keep))
    return out, cloud, ok


def apart(view, t, axis, chosen):
    """The two hands release together. If a quarter of the tray length leaves them too close, move both targets outwards while
    each item still stands on the tray. The base stops earlier because it reserves the diagonal of the item."""
    from estimate import envelope
    room = t.length*.25-.5*max(p.length for p in chosen)-.005; models = geometry().models; z = view.table_z+t.top+.03
    for e in np.arange(0., max(room, .001), .004):
        low = np.stack([np.r_[t.xy+s*axis*(t.length*.25+e), z] for s in (-1, 1)])
        if min(envelope(models, [p.angle for p in chosen], low+[0, 0, .08], low)) > .023: return float(e)
    return float(max(room, 0.))


def tray_infer(original):
    import tray
    def infer(view, replies, offset=0.):
        """The base test first. Then tray and the item on each side of it by measurement, with the model boxes as a preference."""
        try: return original(view, replies, offset)
        except PlanningError as ex: why = str(ex)
        parts, cloud, ok = patches(view); src = [r.get('source') for r in replies]; dst = [r.get('destination') for r in replies]
        big = [p for p in parts if .12 < p.width < .33 and .19 < p.length < .43 and p.length > 1.15*p.width and .003 < p.top < .075]
        need(big, 'no tray in view')
        middle = np.mean([a.xyz[:2] for a in view.arms.values()], axis=0)
        t = max(big, key=lambda p: (max((twin.overlap(p.box, b) for b in dst), default=0.) > .3, -np.linalg.norm(p.xy-middle)))
        axis = np.array([np.cos(t.angle), np.sin(t.angle)]); hands = view.arms['right'].xyz[:2]-view.arms['left'].xyz[:2]
        need(abs(axis @ hands) > .90*np.linalg.norm(hands), 'tray does not span both arms')
        if axis @ hands < 0: axis = -axis
        chosen = []
        for sign in (-1, 1):
            side = [p for p in parts if p is not t and .022 < p.width < .080 and p.length < .125 and .016 < p.top < .13
                    and (p.xy-t.xy) @ axis*sign > t.length*.5+p.width*.4]
            need(side, 'no food item beside the tray')
            off = lambda p: np.linalg.norm(p.xy-t.xy-axis*sign*t.length*.5)
            chosen.append(max(side, key=lambda p: (max(twin.overlap(p.box, b) for b in src) > .2, -off(p))))
        z = cloud[..., 2]-view.table_z; targets = []; contacts = []; angles = []
        offset = offset+apart(view, t, axis, chosen)
        for sign, item in zip((-1, 1), chosen):
            target = t.xy+axis*sign*(t.length*.25+offset); radius = .5*max(item.length, item.width)
            local = ok & (np.linalg.norm(cloud[..., :2]-target, axis=2) < radius) & t.mask
            need(local.sum() >= 40, 'tray side not in view')
            # The lip of a tray is allowed under the item: it is released just above the higher of floor and lip.
            floor = float(np.quantile(z[local], .9)); need(floor < t.top+.004, 'tray side occupied')
            pinch = max(.010, .48*item.top)
            contacts.append(np.r_[item.xy, view.table_z+pinch]); targets.append(np.r_[target, view.table_z+floor+pinch+.004]); angles.append(item.angle)
        other = cloud[ok & ~(t.mask | chosen[0].mask | chosen[1].mask) & (z > .009)]
        if any(len(tray.self_view.near(other, a.xyz)) for a in view.arms.values()):
            (_, other), _ = tray.self_view.remove(view, (None, other), tray.calibration(), strict=True)
        infer.log.append(dict(base_refused=why, tray=num(t.xy), items=[num(p.xy) for p in chosen], edge=[sides(p.box) for p in (t, *chosen)]))
        return chosen, np.array(contacts), np.array(targets), angles, t, other
    infer.log = []
    return infer


def tray_ask(original):
    def asked(obs, planner, prompt, key, start, plans):
        log = []
        try:
            with cutting(log): return original(obs, planner, prompt, key, start, plans)
        except PlanningError as ex:
            return dict(query=prompt, action='pick', source=None, destination=None, failed=str(ex))
        finally:
            if log and plans: plans[-1]['edges'] = dict(cut=list(log))
    return asked


# ---------------------------------------------------------------- install
_done = False


def install():
    """Patch the base in place. Call once, before or after the other wrappers are built, but before the episode."""
    global _done
    if _done: return
    _done = True
    import rel752, tray, tray_io
    qwen.boxes = boxes
    base = c.sequence
    def sequence(env, obs, planner, mode, max_plans, save_frame, recipe):
        return (deposit if recipe.op == 'deposit' else base)(env, obs, planner, mode, max_plans, save_frame, recipe)
    c.sequence = sequence
    rel752.bind_metric = bind_metric(rel752.bind_metric)
    relative = rel752._execute_relative
    def execute(env, obs, planner, args, spec, detail):
        log = []
        with cutting(log): out = relative(env, obs, planner, args, spec, detail)
        if log: detail['cut'] = list(log)
        return out
    rel752._execute_relative = execute
    tray.infer = tray_infer(tray.infer); tray_io.ask = tray_ask(tray_io.ask)
    rollout = tray_io.rollout
    def run(*a, **k):
        tray.infer.log.clear(); out = rollout(*a, **k)
        if tray.infer.log: out['edges'] = tray.infer.log[-1]
        return out
    tray_io.rollout = run
