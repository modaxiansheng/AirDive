"""Object choice by agreement, for the routes that use scripts.twin_table.resolve.

    import bind; bind.install()        # after twin_F has been imported, before the first rollout

The base adds 1.8 x overlap with the model box to a size prior, so clutter of the right size can beat the
object the model named, and a stall over the guess made before the model has answered ends the attempt.
Here the base choice P is kept whenever nothing measured speaks against it:

  1. P agrees with the model boxes: P, unchanged.
  2. target disagrees: the region in the model box if its height and size fit the role, else P if it passes the gates.
  3. source disagrees: compare size (of the noun in the sentence) and overlap, after the gates. Not the colour word:
     two of three staplers in the images had another colour than their sentence. For a target it only ranks sheets.
  4. a model box that covers most of the view is no evidence; equal boxes count for one object only.
  5. nothing passes: one extra question for that object, only with time left. Else P, as in the base.
  6. a stall over the early guess rules that region out and the attempt goes on with the model answer.
  7. a stall while carrying to a target the model box confirms: incline the wrist further, once, then go on.

Gates are physical: can the servo's own three inclinations reach the spot (robot description files), did the hand
just stall there, is it on the side of the hand the sentence names, is a "flat" target really flat.
Inputs: RGB-D, calibration, robot state, instruction, model text. No pose, name, seed or success flag.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import re
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from airdive.geometry import choose_arm, crop
from airdive.planner import PlanningError, Stream
from scripts import twin_eval as twin, twin_table as table

AGREE = .3              # overlap from which a region and a model box mean the same object
COVER = .42             # share of the view: twin_table.components drops larger regions for the same reason
NEAR = .04              # two estimates of one object differ by less than half an object width
THIN = .020             # a mat, pad or coaster is a sheet; anything higher is an object lying there
WORST = -2.8            # sum of log size ratios; below this the thing is not of the asked kind
LEANS = (0., .27, .54)  # inclinations twin_eval.Feedback.move can reach
STEEPER = (.80, 1.05)   # tried only after a measured stall while carrying to a target the model box confirms
ASK_BEFORE = 2.6        # s after the start: recorded one-box answers took 1.5 s (median) to 2.3 s (max), so the first motion stays under 5 s
SIZES = {k: table.PROFILE[k] for k in ("stapler", "mouse", "cup", "bottle", "can", "phone", "shoe")}
SIZES["bell"] = (.091, .098, .057)      # the prior twin_eval.score already uses
BOX = re.compile(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]")
HUES = {"red": ((0, 9), (170, 180)), "orange": ((7, 23),), "yellow": ((21, 38),), "green": ((36, 88),),
        "blue": ((86, 131),), "purple": ((126, 160),), "pink": ((140, 180), (0, 9))}


@dataclass
class State:
    on: bool = False
    log: list = field(default_factory=list)
    fresh: bool = False             # table.scene was called and no choice has been made since
    early: tuple | None = None      # pair chosen before the model answer, until its hover starts
    stalled: tuple | None = None    # (pair, error) of this attempt
    after: bool = False             # this attempt goes on after a stall
    out: list = field(default_factory=list)       # (role, arm, xy) the hand could not reach
    last: tuple | None = None       # last final pair, with the hand
    servo: object = None
    target: object = None           # last target with a witness: things that receive an object stay where they are
    asked: int = 0
    began: float = 0.
    planner: object = None
    trace: object = None


S = State()
_base = {}
_robot = None


# -- measured facts -----------------------------------------------------------------------------------------------
def robot():
    global _robot
    if _robot is None:
        from reach.kin import Robot         # twin_v4/policy/reach/kin.py; finds the files through ROBOTWIN_ROOT
        _robot = Robot()
    return _robot


def reaches(arm, points, yaw, leans=LEANS):
    """Upright, or inclined away from the shoulder as Feedback.move does it."""
    home = robot().hands[arm].home[:2]
    for p in points:
        a = float(np.arctan2(p[1]-home[1], p[0]-home[0]))
        if not robot().feasible(arm, np.repeat([np.asarray(p, float)], len(leans), 0), yaw, np.array(leans), a)[0].any():
            return False
    return True


def named(text):
    s = " ".join(re.findall(r"[a-z]+", text.lower()))
    hands = set(re.findall(r"\b(left|right) (?:robotic )?(?:arm|hand|gripper)\b", s))
    return next(iter(hands)) if len(hands) == 1 and not re.search(r"\b(?:other|both|each) (?:arm|hand)", s) else None


def ruled_out(role, arm, xy):
    return any(r == role and a == arm and np.linalg.norm(xy-q) < NEAR for r, a, q in S.out)


def robot_part(obs, p):
    """A resting hand hangs into the view at the left edge and joins what lies under it. Its region has points around the
    hand and above the finger tips; an object standing below a hand has none there. Asked only of a model box the base
    did not follow: one stored clock win has the clock itself joined to the hand."""
    if p.points is None:
        return False
    for a in obs.arms.values():
        near = np.linalg.norm(p.points-a.xyz, axis=1) < .15
        if near.mean() > .25 and (near & (p.points[:, 2] > a.xyz[2]+.01)).mean() > .01:
            return True
    return False


def source_ok(obs, role, p, arm_name=None):
    arm, high, yaw, pinch = _base["grasp"](obs, role, p, None, 0)
    if ruled_out("source", arm, p.xy) or (arm_name and arm != arm_name):
        return False
    return reaches(arm, (high, np.r_[high[:2], obs.table_z+pinch]), yaw)


def target_ok(obs, roles, src, p):
    arm, high, yaw, pinch = _base["grasp"](obs, roles.source, src, p, 0)
    if ruled_out("target", arm, p.xy) or (roles.receiver in table.FLAT and not flat(obs, p)):
        return False
    z = obs.table_z
    top = z+max(.10, pinch+p.height+.037)
    return reaches(arm, (np.r_[p.xy, top], np.r_[p.xy, z+p.height+pinch+.005]), yaw)


def flat(obs, p):
    """Low masks also cut slices out of tall things. A sheet has nothing higher over its own footprint."""
    if p.height > THIN:
        return False
    cloud, valid = crop(obs.camera, p.box)
    z = cloud[..., 2]-obs.table_z
    return bool(valid.any() and (z[valid] > THIN).mean() < .2)


def separate(a, b):
    return a is not b and twin.overlap(a.box, b.box) < .45 and np.linalg.norm(a.xy-b.xy) > .045


# -- words ---------------------------------------------------------------------------------------------------------
STOP = set("the a an and to of on onto in into up with using use it its then from left right arm hand put place set pick "
           "grab take lift move drop stick transfer position".split())


def phrase(text, noun):
    """Words directly in front of the first mention of the noun."""
    words = re.findall(r"[a-z-]+", text.lower())
    for i, w in enumerate(words):
        if w == noun or w == noun+"s" or (len(noun) > 3 and w.endswith(noun)):
            j = i
            while j and words[j-1] not in STOP and i-j < 5:
                j -= 1
            return words[j:i+1]
    return []


def noun_of(text, role):
    """The generic role 'object' hides the kind of thing the sentence names first."""
    if role != "object":
        return role
    words = re.findall(r"[a-z]+", text.lower())
    found = [(words.index(n), n) for n in SIZES if n in words]
    return min(found)[1] if found else role


def colour(words, rgb):
    """+1 the colour word fits, -1 it does not, 0 no word or no colour."""
    want = [w for w in words if w in HUES or w in ("white", "black", "gray", "grey", "silver")]
    if not want or rgb is None:
        return 0
    h, s, v = (int(x) for x in cv2.cvtColor(np.uint8([[np.clip(rgb, 0, 255)]]), cv2.COLOR_RGB2HSV)[0, 0])
    def fits(w):
        if w in HUES:
            return s > 60 and v > 40 and any(a <= h <= b for a, b in HUES[w])
        return v < 80 if w == "black" else s < 60 and (v > 150 if w == "white" else 50 < v < 215)
    return 1 if any(map(fits, want)) else -1


# -- size ----------------------------------------------------------------------------------------------------------
def shape(p, role, noun=None):
    """Base score without the box. For 'object' with a known noun, the size of that noun."""
    value = table.fit(p, role, None)
    if value is None or noun in (None, role) or noun not in SIZES:
        return value
    size = np.array([*p.size, max(p.height, .002)])
    return -float(abs(np.log(size/np.array(SIZES[noun]))) @ [1., 1., .72])


# -- regions inside a model box ------------------------------------------------------------------------------------
def inside(obs, box, role):
    """The thing in a model box when the base has no region for it: merged with a neighbour, or a sheet on a cloth."""
    h, w = obs.camera.depth.shape
    b = np.asarray(box, float)
    m = .06*np.array([b[2]-b[0], b[3]-b[1]])
    wide = np.clip(np.r_[b[:2]-m, b[2:]+m], 0, 1000)
    x0, y0, x1, y1 = np.rint(wide*[w, h, w, h]/1000).astype(int)
    if min(x1-x0, y1-y0) < 5:
        return None
    cloud, valid = crop(obs.camera, tuple(wide))
    rgb = obs.camera.rgb[y0:y1, x0:x1].astype(float)
    z = cloud[..., 2]-obs.table_z
    if role in table.FLAT:
        mask = sheet(rgb, valid & (abs(z) < THIN))
    else:
        mask = valid & (z > .004) & (z < .30)
        d = obs.camera.depth[y0:y1, x0:x1].astype(float)
        for axis in (0, 1):                 # cut where the surface jumps to something behind it
            jump = abs(np.diff(d, axis=axis)) > .03
            mask &= ~np.pad(jump, ((0, 1), (0, 0)) if axis == 0 else ((0, 0), (0, 1)))
    if mask is None or mask.sum() < 18:
        return None
    use = middle(mask)
    if role not in table.FLAT:
        # Behind a standing object the box also shows folds and the far edge of the cloth. They join it only near the table.
        top = float(np.quantile(z[use], .97))
        if top > .06:
            high = middle(use & (z > .3*top))
            gap = cKDTree(cloud[high][:, :2]).query(cloud[use][:, :2])[0]
            use[use] = gap < .02            # and the foot under it
    if use.sum() < max(18, .22*use.size):   # the model boxes are tight: a fragment is not the named object
        return None
    full = np.zeros((h, w), bool)
    full[y0:y1, x0:x1] = use
    points = crop(obs.camera, (0, 0, 1000, 1000))[0]
    found = list(table.components(points, obs.camera.rgb, full, obs.table_z))
    return found[0] if len(found) == 1 else None


def middle(mask):
    """The connected part that is large and near the centre of the box."""
    n, lab, stats, mid = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    size = np.array(mask.shape[::-1])
    value = stats[1:, cv2.CC_STAT_AREA]*np.exp(-6*np.sum(((mid[1:]+.5)/size-.5)**2, axis=1))
    return lab == 1+int(value.argmax())


def sheet(rgb, valid):
    """Pixels of a coloured sheet: nearer to the colour of the middle than to the colour of the border."""
    h, w = valid.shape
    ring = np.ones((h, w), bool)
    a, b = max(1, h//14), max(1, w//14)
    ring[a:-a, b:-b] = False
    core = np.zeros((h, w), bool)
    core[int(.3*h):int(.7*h)+1, int(.3*w):int(.7*w)+1] = True
    if (core & valid).sum() < 12 or (ring & valid).sum() < 12:
        return None
    c, r = (np.median(rgb[k & valid], axis=0) for k in (core, ring))
    if np.linalg.norm(c-r) < 40:
        return None
    mask = valid & (np.linalg.norm(rgb-c, axis=2) < .5*np.linalg.norm(c-r))
    return cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), "uint8")) > 0


# -- model answer --------------------------------------------------------------------------------------------------
def answers(plan):
    """Boxes of the answer, cut at the image edge. The client refuses a whole answer for a box 1 pixel too wide."""
    if plan is not None:
        return tuple(plan.source), tuple(plan.destination)
    size = getattr(S.trace, "size", None)
    out = []
    for b in BOX.findall(getattr(S.trace, "text", "") or "") if size else ():
        v = np.clip(np.array(b, float)*1000/np.r_[size, size], 0, 1000)
        if min(v[2:]-v[:2]) >= 8:
            out.append(tuple(v.tolist()))
    return (out+[None, None])[:2] if out else (None, None)


def usable(box):
    return box is not None and (box[2]-box[0])*(box[3]-box[1]) < COVER*1e6


def matched(parts, box, role, obs):
    found = [(twin.overlap(p.box, box), i, p) for i, p in enumerate(parts) if twin.overlap(p.box, box) >= AGREE]
    for _, _, p in sorted(found, reverse=True):
        v = shape(p, role)
        if v is not None and v > WORST and (role not in table.FLAT or flat(obs, p)):
            return p
    p = inside(obs, box, role)
    v = shape(p, role) if p is not None else None
    return p if v is not None and v > WORST else None


def ask(obs, name, hide, note):
    """One more question for one object. The other object is painted over so that it cannot be named again."""
    if S.asked or S.planner is None:
        return None
    moved = S.servo is not None and S.servo.log
    if not moved and perf_counter()-S.began > ASK_BEFORE:
        return None
    S.asked += 1
    rgb = obs.camera.rgb.copy()
    h, w = rgb.shape[:2]
    if hide is not None:
        x0, y0, x1, y1 = np.rint(np.array(hide)*[w, h, w, h]/1000).astype(int)
        rgb[y0:y1, x0:x1] = np.median(rgb[int(.5*h):].reshape(-1, 3), axis=0)
    trace = Stream()
    query = "grab the "+name
    try:
        box = tuple(S.planner.predict(rgb, query, [], trace).source)
    except PlanningError:
        box = None
    note["asked"] = dict(query=query, text=trace.text, ms=trace.total_ms)
    return box if usable(box) and twin.overlap(box, hide) < AGREE else None


# -- the choice ---------------------------------------------------------------------------------------------------
def choose(obs, parts, roles, plan, note):
    error = base = None
    try:
        base = _base["resolve"](obs, parts, roles, plan)
    except PlanningError as exc:
        error = exc
    sb, db = answers(plan)
    noun, hand = noun_of(obs.instruction, roles.source), named(obs.instruction)
    note.update(boxes=[sb, db], noun=noun, hand=hand)
    if roles.receiver is None:
        db = None
    p0, d0 = base if base else (None, None)
    same = sb is not None and db is not None and twin.overlap(sb, db) > .6
    if same:                                # one object was found twice: which reading leaves the better pair?
        m = next((p for p in sorted(parts, key=lambda p: -twin.overlap(p.box, sb)) if twin.overlap(p.box, sb) >= AGREE), None)
        def reading(role, name, other, its):
            v = shape(m, role, name) if m is not None else None
            rest = [x for p in parts if m is not None and separate(p, m) for x in [shape(p, other, its)] if x is not None]
            return -9. if v is None else v+max([-4.5, *rest])
        if reading(roles.receiver, None, roles.source, noun) > reading(roles.source, noun, roles.receiver, None):
            sb = None
        else:
            db = None
        note["equal boxes"] = "target" if sb is None else "source"
    sb, db = (x if usable(x) else None for x in (sb, db))
    agrees = lambda p, b: p is not None and b is not None and twin.overlap(p.box, b) >= AGREE
    s_out = p0 is not None and not source_ok(obs, roles.source, p0)      # not even agreement brings the hand there
    if agrees(p0, sb) and not s_out and (roles.receiver is None or agrees(d0, db)):
        note["rule"] = "agree"
        S.target = d0
        return p0, d0

    # Target first: where the model box holds something of the right kind it is the better witness.
    d_model = matched(parts, db, roles.receiver, obs) if db is not None else None

    def rank_source(d):
        """Best source by the base prior among those that pass the gates, nearest named hand first."""
        for h in ((hand, None) if hand else (None,)):
            bank = [(shape(p, roles.source, noun), i, p) for i, p in enumerate(parts) if d is None or separate(p, d)]
            for v, _, p in sorted((x for x in bank if x[0] is not None and x[0] > -4.5), key=lambda x: (-x[0], x[1])):
                if source_ok(obs, roles.source, p, h):
                    return p
        return None

    def pick_source(d):
        free = lambda p: p is not None and (d is None or separate(p, d))
        ok = lambda p, h: free(p) and source_ok(obs, roles.source, p, h)
        if free(p0) and agrees(p0, sb) and not s_out:
            return p0, "source agrees"
        m = matched(parts, sb, roles.source, obs) if sb is not None else None
        if m is not None and robot_part(obs, m):
            m = None
        # The base compares every 'object' with one average size. If the sentence names the kind, use its size.
        first = p0 if noun == roles.source else rank_source(d) or p0
        for h in ((hand, None) if hand else (None,)):
            a, b = ok(first, h), m is not first and ok(m, h)
            if a and b:
                def value(p, near):
                    v = shape(p, roles.source, noun)
                    return (-9. if v is None else v)+1.8*near           # the weights of the base
                # A region we had to cut out of the box is weaker evidence than one the depth image separates.
                own = any(m is p for p in parts)
                va, vb = value(first, twin.overlap(first.box, sb)), value(m, twin.overlap(m.box, sb) if own else .5)
                note["source scores"] = [round(va, 2), round(vb, 2)]
                return (m, "source: model") if vb > va else (first, "source: program")
            if a:
                return first, "source: program"
            if b:
                return m, "source: model"
            if h:
                other = rank_source(d)
                if other is not None and choose_arm(obs, other.xy) == h:
                    return other, "source: next best, named hand"
        return rank_source(d), "source: next best"

    def pick_target(s):
        look = phrase(obs.instruction, roles.receiver)
        good = lambda p: p is not None and separate(s, p) and target_ok(obs, roles, s, p)
        if agrees(d0, db) and separate(s, d0) and not ruled_out("target", choose_arm(obs, s.xy), d0.xy):
            return d0, "target agrees"
        if d_model is not None and separate(s, d_model) and (good(d_model) or not good(d0)):
            return d_model, "target: model"
        if good(d0) and colour(look, d0.color) >= 0:
            return d0, "target: program"
        bank = [(v+1.2*colour(look, p.color), i, p) for i, p in enumerate(parts) for v in [shape(p, roles.receiver)]
                if v is not None and v > -4.5]
        for _, _, p in sorted(bank, key=lambda x: (-x[0], x[1])):
            if good(p):
                return p, "target: next best"
        if good(S.target):
            return S.target, "target: as before"
        return None, "target: none"

    s, why = pick_source(d_model)
    if s is None and roles.source == "object" and noun == "object":
        why = "source: none"
    if s is None:
        name = " ".join(phrase(obs.instruction, noun)) or noun
        box = ask(obs, name, d_model.box if d_model is not None else db, note)
        s = matched(parts, box, roles.source, obs) if box is not None else None
        if s is None or not source_ok(obs, roles.source, s) or d_model is not None and not separate(s, d_model):
            note["rule"] = "nothing better"
            if error:
                raise error
            return base
        why = "source: asked"
    if roles.receiver is None:
        note["rule"] = why
        return s, None
    d, how = pick_target(s)
    if d is None:
        name = {"mat": "colored mat", "stand": "phone stand" if roles.source == "phone" else "display stand"}.get(
            roles.receiver, roles.receiver)
        box = ask(obs, name, s.box, note)
        d, how = (matched(parts, box, roles.receiver, obs), "target: asked") if box is not None else (None, "")
    if d is None or not separate(s, d):
        note["rule"] = "nothing better"
        if error:
            raise error
        return base
    note["rule"] = why+"; "+how
    if how in ("target agrees", "target: model", "target: asked"):
        S.target = d
    return s, d


# -- wrappers -----------------------------------------------------------------------------------------------------
def scene(obs, roles):
    S.fresh, S.early, S.stalled, S.after = True, None, None, False
    return _base["scene"](obs, roles)


def resolve(obs, parts, roles, plan=None):
    if not S.on:
        return _base["resolve"](obs, parts, roles, plan)
    preview = S.fresh and plan is None
    S.fresh = False
    if preview:
        remember()
        kept = parts
        if S.out:           # a later attempt must not start over the spot that was just out of reach
            kept = [p for p in parts if not any(np.linalg.norm(p.xy-q) < NEAR for _, _, q in S.out)]
        S.early = _base["resolve"](obs, kept, roles)
        return S.early
    remember()
    note = dict(early=[p.box for p in S.early or () if p is not None])
    S.log.append(note)
    try:
        pair = choose(obs, parts, roles, plan, note)
    except PlanningError:
        if S.stalled:
            raise S.stalled[1]
        raise
    if S.stalled and pair[0] is S.stalled[0][0]:
        note["rule"] = "stalled, no other object"
        raise S.stalled[1]
    note["pair"] = [p.box if p is not None else None for p in pair]
    S.early = None
    S.last = pair, choose_arm(obs, pair[0].xy), len(S.servo.log) if S.servo is not None else 0
    return pair


def remember():
    """A carry that stalled has measured that this target is out of reach for that hand."""
    if S.last is None or S.servo is None or S.last[0][1] is None:
        return
    (_, d), arm, start = S.last
    carry = [m for m in S.servo.log[start:] if m["phase"] in ("transport", "place") and m["arm"] == arm]
    if carry and carry[-1].get("error_m", 0.) > .024:
        S.out.append(("target", arm, np.array(d.xy)))
    S.last = None


def hover(servo, pose):
    S.servo = servo
    early, S.early = S.early, None
    if not S.on or early is None:
        return _base["hover"](servo, pose)
    try:
        return _base["hover"](servo, pose)
    except PlanningError as exc:
        if not str(exc).startswith(("approach stalled", "approach rejected by the arm model", "approach already failed here")):
            raise
        S.out.append(("source", pose[0], np.array(early[0].xy)))
        S.stalled, S.after = (early, exc), True


def grasp(obs, role, src, dst, attempt=0):
    # After a stall the base would now be in its second attempt. Keep that grasp.
    return _base["grasp"](obs, role, src, dst, max(1, attempt) if S.on and S.after else attempt)


def transfer(obs, servo, src, pose, *args, **kwargs):
    """The base stops at 31 degrees. If the carry to a confirmed target stalls there, incline further and go on."""
    if not S.on or S.target is None or S.last is None or S.last[0][1] is not S.target:
        return _base["transfer"](obs, servo, src, pose, *args, **kwargs)
    move, own, tilted = servo.move, servo.__dict__.get("move"), []

    def steeper(arm, xyz, opening, yaw, phase, **kw):
        try:
            return move(arm, xyz, opening, yaw, phase, **kw)
        except PlanningError as exc:
            if phase != "transport" or not ("stalled" in str(exc) or "rejected by the arm model" in str(exc)) or servo.env.proprio()[arm].opening < .025:
                raise
            home = servo.env.origin[arm]
            for lean in STEEPER:
                if not reaches(arm, (xyz,), yaw, (lean,)):
                    continue
                servo.lean[arm] = (lean, float(np.arctan2(xyz[1]-home[1], xyz[0]-home[0])))
                tilted.append(arm)
                try:
                    move(arm, xyz, opening, yaw, phase, **kw)
                except PlanningError:
                    continue
                S.log[-1]["steeper"] = lean
                return
            raise exc

    servo.move = steeper
    try:
        return _base["transfer"](obs, servo, src, pose, *args, **kwargs)
    finally:
        del servo.move
        if own is not None:
            servo.move = own
        for arm in tilted:
            servo.lean[arm] = (0., 0.)


def ground(planner, obs, query, trace):
    h, w = obs.camera.rgb.shape[:2]
    side = getattr(planner, "size", None)
    S.planner, S.trace = planner, SimpleNamespace(text="", size=None)
    try:
        return _base["ground"](planner, obs, query, trace)
    finally:
        if side:            # the image size the client uses, see airdive.qwen.FrozenQwen.predict
            S.trace.size = [max(28, round(v*side/max(h, w)/28)*28) for v in (w, h)]
        S.trace.text = trace.text


def _episode(run):
    def inner(env, obs, planner, roles, *args, **kwargs):
        global S
        S = State(on=roles.source not in {"item", *table.BLOCKS} and roles.receiver != "tower", began=perf_counter())
        try:
            record = run(env, obs, planner, roles, *args, **kwargs)
            if S.on:
                record["bind"] = dict(choices=S.log, asked=S.asked, ruled_out=[(r, a, q.tolist()) for r, a, q in S.out])
            return record
        finally:
            S.on = False
    return inner


def install():
    if _base:
        return
    robot()                 # read before any observation exists; a missing file must stop the launch, not the episode
    import twin_F
    _base.update(resolve=table.resolve, hover=table.hover, grasp=table.grasp, scene=table.scene, ground=twin.ground,
                 transfer=table.transfer)
    table.resolve, table.hover, table.grasp, table.scene, twin.ground = resolve, hover, grasp, scene, ground
    table.transfer = transfer
    table.tabletop, twin_F._series = _episode(table.tabletop), _episode(twin_F._series)
