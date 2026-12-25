"""A usable second look for RoboTwin: block towers, bowl stacks, the series loop and the fallback loops.

    import relook; relook.install()          # once, before the first episode, after the policy folder is on sys.path

What changes against rt758merge, and only here:
  * Memory. Every block or bowl seen at the first look keeps its position, size, colour and hand. The position is moved
    by the measured displacement of the hand between grasp and release. A later look is read against it.
  * Hands out of the picture. Before a later look an open hand moves back over its own side; its pixels are removed from the depth
    image with the public robot description. A held object is set down first.
  * No command the arm model rejects. Upright wrist, or one of the two inclinations twin_eval.Feedback itself would try.
  * The same failed command is never sent twice.
  * More than two plans only if the look or the choice changed.
  * Bowls: the receiver and the source come from the group of vessels most alike. All bowl-stacking sentences go here.

Inputs: RGB-D, calibration, measured hand state, instruction. No object pose, name, seed, start number or success flag is read;
`servo.done` is the environment's end-of-episode signal, as everywhere in the base program.
Constants are metres and have the reason next to them. These rules were written after looking at losses of the 250 public starts.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from queue import Queue
from time import perf_counter
import re

import cv2
import numpy as np

from airdive import control as servo_control
from airdive.api import Target
from airdive.geometry import choose_arm, contact, crop, destination
from airdive.planner import PlanningError, Stream
from scripts import motion_eval, twin_eval as twin, twin_table as table
import compose559 as compose
import twin_F as control

MODEL_CALLS = 4         # most model calls of one episode (fallback loop). Towers and bowls stay at two or fewer.
LOOKS = 7               # most looks of one tower or bowl episode: three transfers, each allowed one repeat, and a last check
LEANS = (0., .27, .54)  # the wrist inclinations twin_eval.Feedback already uses
FINGER = .045           # travel of one finger, open hand (URDF)
SAME = .010             # two commands closer than this are the same command; the servo itself accepts 8 mm

_base = {}


def need(ok, why):
    if not ok:
        raise PlanningError(why)


# ---------------------------------------------------------------- arm model
_robot = None


def robot():
    global _robot
    if _robot is None:
        from reach.kin import Robot
        _robot = Robot()
    return _robot


def upright_ok(hand, points, yaw, lean=0., azimuth=0.):
    points = np.atleast_2d(np.asarray(points, float))
    return robot().feasible(hand, points, yaw, lean, azimuth)[0].any((1, 2))


def servo_ok(hand, points, yaw, origin, leans=LEANS):
    """Per point: can Feedback reach it, upright or with an inclination it adds after a stall (away from the hand's start)?"""
    points = np.atleast_2d(np.asarray(points, float))
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(points),))
    az = np.arctan2(points[:, 1]-origin[1], points[:, 0]-origin[0])
    out = np.zeros(len(points), bool)
    for lean in leans:
        todo = np.flatnonzero(~out)
        if len(todo):
            out[todo] = upright_ok(hand, points[todo], yaw[todo], lean, az[todo])
    return out


def hand_pixels(obs, attitude_of, margin=.018):
    """Pixels on either robot arm. margin: collision spheres are inscribed in places, plus one pixel (6 mm at table range)."""
    from reach.kin import attitude
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    mask = np.zeros(valid.shape, bool)
    use = valid & (cloud[..., 2] > obs.table_z+.004)
    pts = cloud[use]
    hit = np.zeros(len(pts), bool)
    for name, state in obs.arms.items():
        hand = robot().hands[name]
        joints = None
        if name not in attitude_of:
            joints = np.zeros((1, 6))
        else:
            yaw, lean, az = attitude_of[name]
            best = None
            for turn in (0., np.pi):
                q, ok, _ = hand.ik(state.xyz, attitude(yaw+turn, lean, az))
                for j in q[0][ok[0]]:
                    if best is None or np.abs(j).max() < np.abs(best).max():
                        best = j
            if best is not None:
                joints = best[None]
        if joints is not None:
            for centre, r in zip(hand.balls(*hand.frames(joints))[0], hand.ball_r):
                hit |= ((pts-centre)**2).sum(1) < (r+margin)**2
        # Fingers follow the opening, the description's spheres do not: a slab around the pinch point, open width.
        rel = pts-state.xyz
        hit |= (np.linalg.norm(rel[:, :2], axis=1) < FINGER+.02) & (rel[:, 2] > -.010) & (rel[:, 2] < .16)
    mask[use] = hit
    return mask


def without_hands(obs, attitude_of):
    """Same observation with no depth on the robot. Colour is unchanged, so the model sees the real picture."""
    try:
        mask = hand_pixels(obs, attitude_of)
    except (ImportError, OSError, ValueError, KeyError):
        return obs, None
    depth = np.where(mask, np.nan, obs.camera.depth)
    return replace(obs, camera=replace(obs.camera, depth=depth)), mask


# ---------------------------------------------------------------- servo with a memory of failures
class Careful(twin.Feedback):
    """Feedback that refuses, before moving, what the arm model rejects or what has already failed.

    Commands that pass are exactly those of Feedback.
    """
    def __init__(self, measured, note=None):
        super().__init__(measured)
        self.failed, self.note, self.posture = [], note if note is not None else [], {}

    def tried(self, arm, xyz, yaw):
        turn = [abs((yaw-y+np.pi/2) % np.pi-np.pi/2) for _, _, y in self.failed]
        return any(a == arm and np.linalg.norm(p-np.asarray(xyz)) < SAME and t < .1
                   for (a, p, _), t in zip(self.failed, turn))

    def reachable(self, arm, xyz, yaw):
        try:
            lean, az = self.lean.get(arm, (0., 0.))
            if lean and upright_ok(arm, xyz, yaw, lean, az)[0]:
                return True
            return bool(servo_ok(arm, xyz, yaw, self.env.origin[arm])[0])
        except (ImportError, OSError, KeyError) as exc:        # no robot description: behave as the base program
            self.note.append(dict(arm_model=type(exc).__name__))
            return True

    def move(self, arm, xyz, opening, yaw, phase, **kw):
        if self.done:
            return
        if phase not in ("grasp", "release", "press"):
            # A wrist inclined further than Feedback does by itself (bind.py, after a stall) makes it another command.
            need(self.lean.get(arm, (0., 0.))[0] > LEANS[-1] or not self.tried(arm, xyz, yaw), f"{phase} already failed here")
            if not self.reachable(arm, xyz, yaw):
                self.failed.append((arm, np.array(xyz, float), float(yaw)))
                raise PlanningError(f"{phase} rejected by the arm model")
        start = self.lean.get(arm, (0., 0.))
        try:
            super().move(arm, xyz, opening, yaw, phase, **kw)
        except PlanningError:
            self.failed.append((arm, np.array(xyz, float), float(yaw)))
            raise
        finally:
            last = self.log[-1] if self.log else None
            if last and last["arm"] == arm and "lean" in last:
                lean, (old, az) = last["lean"], start
                if lean != old:                 # the direction Feedback takes when it inclines the wrist
                    o = self.env.origin[arm]
                    az = float(np.arctan2(xyz[1]-o[1], xyz[0]-o[0]))
                self.posture[arm] = (float(yaw), lean, az)


def holding(log, state):
    """(arm, grasp entry) for a hand that closed on something and was not told to open since."""
    out = []
    for arm, now in state.items():
        last = [m for m in log if m["arm"] == arm]
        if not last or last[-1]["opening"] > .5 or now.opening < .025:
            continue
        grasp = [m for m in last if m["phase"] == "grasp"]
        if grasp:
            out.append((arm, grasp[-1]))
    return out


def set_down(servo, table_z):
    """Never look, or pick again, with an object in the hand. Open where it already rests, otherwise bring it back."""
    for arm, grasp in holding(servo.log, servo.env.proprio()):
        if servo.done:
            return
        last = [m for m in servo.log if m["arm"] == arm][-1]
        now = servo.env.proprio()[arm].xyz
        yaw = last["yaw"]
        try:
            if last["phase"] != "place":
                back = np.array(grasp["xyz"], float)
                servo.move(arm, np.r_[back[:2], max(now[2], back[2]+.05)], 0., yaw, "transport")
                servo.move(arm, back+[0., 0., .003], 0., yaw, "lower")
        except PlanningError:
            pass                                   # it is still in the hand; opening here is the only thing left
        if not servo.done:
            here = servo.env.proprio()[arm].xyz.copy()
            servo.move(arm, here, 1., yaw, "release", dwell=3)
            if not servo.done:
                try:
                    servo.move(arm, here+[0., 0., .09], 1., yaw, "retract")
                except PlanningError:
                    pass


def park(servo, obs, keep=()):
    """Move every hand that has worked back over its own side, open, before the next picture.

    keep: 3-D points that must be seen. A hand already beside all of them does not move.
    """
    camera = obs.camera

    def pixel(p):
        v = camera.T[:3, :3].T @ (np.asarray(p, float)-camera.T[:3, 3])
        q = camera.K @ v
        return q[:2]/max(q[2], 1e-6)
    moved = {m["arm"] for m in servo.log}
    for arm in sorted(moved):
        if servo.done:
            return
        now = servo.env.proprio()[arm]
        home = servo.env.origin[arm]
        yaw = servo.posture.get(arm, (0., 0., 0.))[0]
        hide = False
        for p in keep:
            u, tip, wrist = pixel(p), pixel(now.xyz), pixel(now.xyz+[0., 0., .15])
            t = np.clip((u-tip) @ (wrist-tip)/max(1e-6, (wrist-tip) @ (wrist-tip)), 0., 1.)
            # 90 mm covers the open hand and a 70 mm rim next to it, in pixels at that range.
            scale = camera.K[0, 0]/max(.3, np.linalg.norm(np.asarray(p)-camera.T[:3, 3]))
            hide |= np.linalg.norm(u-tip-t*(wrist-tip)) < .09*scale
        if keep and not hide or np.linalg.norm(now.xyz[:2]-home[:2]) < .05:
            continue
        for part in (1., .85, .7, .55):
            goals = [np.r_[now.xyz[:2]+part*(home[:2]-now.xyz[:2]), z] for z in (max(now.xyz[2], obs.table_z+.15),
                                                                                  obs.table_z+.15, obs.table_z+.12)]
            good = [g for g in goals if servo.reachable(arm, g, yaw) and not servo.tried(arm, g, yaw)]
            if good:
                try:
                    servo.move(arm, good[0], 1., yaw, "clear", tolerance=.018)
                except PlanningError:
                    continue
                break


# ---------------------------------------------------------------- memory
@dataclass
class Item:
    name: str
    xy: np.ndarray
    base: float             # height of its underside above the table
    height: float           # its own height
    size: np.ndarray
    yaw: float = 0.
    rim: float = 0.
    colour: np.ndarray | None = None
    hand: str | None = None
    moved: bool = False

    @property
    def top(self):
        return self.base+self.height


@dataclass
class Memory:
    kind: str
    table: float
    items: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    read: int = 0
    held: dict = field(default_factory=dict)

    def follow(self, log):
        """Carry remembered positions along with every measured grasp-to-release displacement."""
        for m in log[self.read:]:
            self.read += 1
            if "actual" not in m:
                continue
            p, arm = np.asarray(m["actual"], float), m["arm"]
            if m["phase"] == "grasp" and self.items:
                near = min(self.items.values(), key=lambda i: abs(np.linalg.norm(i.xy-p[:2])-i.rim))
                # Within half a hand opening of the object, at its height, and something is between the fingers.
                if (abs(np.linalg.norm(near.xy-p[:2])-near.rim) < FINGER and m["aperture"] > .025
                        and near.base-.02 < p[2]-self.table < near.top+.02):
                    self.held[arm] = (near.name, p)
            elif m["phase"] == "release" and arm in self.held:
                name, start = self.held.pop(arm)
                it = self.items[name]
                it.xy = it.xy+(p-start)[:2]
                it.base = max(0., it.base+float((p-start)[2]))
                it.moved, it.hand = True, arm
                if it.base < .012:           # release heights above the table are 5-8 mm of deliberate play
                    it.base = 0.
                self.notes.append(dict(moved=name, xy=it.xy.round(4).tolist(), base=round(it.base, 4), hand=arm))


_session = None             # memory of the running tower episode; None everywhere else


def _palette_mask(obs, colour):
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    z = cloud[..., 2]-obs.table_z
    h, s, v = cv2.split(cv2.cvtColor(obs.camera.rgb, cv2.COLOR_RGB2HSV))
    palette = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")     # limits as in twin_F
    index = np.digitize(h, [7, 22, 35, 86, 99, 133, 154, 171]) % 8
    return cloud, z, valid & (z > .009) & (z < .24) & (s > 65) & (v > 40) & (index == palette.index(colour))


def confirm_block(obs, colour, item):
    """The remembered block, if its top face is seen where the hand left it. Otherwise None."""
    cloud, z, mask = _palette_mask(obs, colour)
    side = float(np.mean(item.size))
    near = mask & (np.linalg.norm(cloud[..., :2]-item.xy, axis=-1) < .95*side)
    face = near & (np.abs(z-item.top) < .010)      # play at release 2-8 mm, depth noise below 2 mm
    n = int(face.sum())
    if n < 12:
        return None
    pts = cloud[near]
    top = float(np.quantile(cloud[face][:, 2], .9)-obs.table_z)
    use = near & (z > top-.004)
    centre, spans, angle = cv2.minAreaRect(np.ascontiguousarray(cloud[use][:, :2], dtype=np.float32))
    whole = min(spans) > .8*side and max(spans) < 1.25*side
    xy = np.array(centre) if whole else item.xy.copy()
    yaw = float(np.deg2rad((angle+45) % 90-45)) if whole else item.yaw
    v, u = np.nonzero(near)
    h, w = near.shape
    box = tuple((np.array([u.min(), v.min(), u.max()+1, v.max()+1])*1000/[w, h, w, h]).tolist())
    return table.Region(box, xy, xy.copy(), top, np.full(2, side), yaw, 0., np.median(obs.camera.rgb[near], axis=0), pts)


def find_block(obs, colour, item):
    """A remembered block that is no longer where it was left: exactly one component of its colour and size."""
    cloud, z, mask = _palette_mask(obs, colour)
    side = float(np.mean(item.size))
    out = []
    for p in table.components(cloud, obs.camera.rgb, mask, obs.table_z):
        face = p.points[p.points[:, 2] > obs.table_z+p.height-.004, :2].astype(np.float32)
        if len(face) < 12:
            continue
        centre, spans, angle = cv2.minAreaRect(face)
        if min(spans) > .8*side and max(spans) < 1.2*side:
            out.append(replace(p, xy=np.array(centre), size=np.sort(spans), yaw=float(np.deg2rad((angle+45) % 90-45))))
    return out[0] if len(out) == 1 else None


def coloured_blocks(obs, order, hints=None):
    found = _base["coloured"](obs, order, hints)
    mem = _session
    if mem is None or mem.kind != "blocks":
        return found
    if not mem.items:
        for c, p in found.items():
            mem.items[c] = Item(c, p.xy.copy(), 0., float(p.height), np.asarray(p.size, float), p.yaw)
        return found
    for c in order:
        it, seen = mem.items.get(c), found.get(c)
        if it is None:
            if seen is not None:
                mem.items[c] = Item(c, seen.xy.copy(), 0., float(np.mean(seen.size)), np.asarray(seen.size, float), seen.yaw)
            continue
        if seen is None:
            part = confirm_block(obs, c, it) or find_block(obs, c, it)
            if part is not None:
                found[c] = part
                mem.notes.append(dict(recovered=c, xy=part.xy.round(4).tolist(), top=round(part.height, 4)))
        else:
            it.xy, it.base = seen.xy.copy(), max(0., float(seen.height)-it.height)
            if it.base < .012:
                it.base = 0.
    return found


# ---------------------------------------------------------------- towers
def clear_centre(obs, support, upper):
    """twin_F._centre, moved to a free piece of table when something stands there."""
    nominal = _base["centre"](obs, support, upper)
    if np.linalg.norm(nominal-support.xy) <= .025:
        return nominal
    cloud, valid, z = _cloud(obs)
    side = float(np.mean(support.size))
    # Points of the two blocks themselves do not count. Eight points above 9 mm (block mask limit) under the block's
    # footprint (half its diagonal) is an object, not noise. A free spot stays exactly the base's.
    own = np.zeros(valid.shape, bool)
    for p in (support, upper):
        own |= np.linalg.norm(cloud[..., :2]-p.xy, axis=-1) < .75*side
    under = valid & ~own & (z > .009) & (z < .24) & (np.linalg.norm(cloud[..., :2]-nominal, axis=-1) < .71*side)
    if under.sum() < 8:
        return nominal
    shifts = [np.zeros(2)]+[r*np.array([np.cos(a), np.sin(a)]) for r in (2*side, 3*side)
                            for a in np.arange(8)*np.pi/4]        # one and two block widths of free space further
    for d in shifts:
        try:
            return control.free_center(cloud, valid, obs.table_z, nominal+d, support.xy, upper.xy, support.size)
        except PlanningError:
            continue
    return nominal


def tower_preview(obs, recipe):
    """compose559.tower_preview without tests on blocks that already stand in the tower."""
    objects = {}
    base, upper, level = control.next_blocks(obs, recipe.items, seen=objects)
    required = bool(re.search(r"\bcent(er|re)\b", obs.instruction.lower()))
    centre = base.xy
    if level == 0:
        if len(recipe.items) == 3:
            centre = control._both_arms_center(obs, base, upper, required)
        elif required:
            centre = control._centre(obs, base, upper)
    arms = {}
    for c in recipe.items:
        obj = objects.get(c)
        if obj is None:
            continue
        i = recipe.items.index(c)
        explicit = recipe.arms[i] if recipe.arms else None
        if level and i <= level:
            arms[c] = explicit or choose_arm(obs, obj.xy)
            continue
        arm = compose.bind_arm(obs, np.r_[obj.xy, obs.table_z+obj.height*.5], explicit)
        compose.need(np.linalg.norm(obs.arms[arm].xyz[:2]-centre) < .55, "outside delivery reach preview")
        arms[c] = arm
    return dict(level=level, items=list(recipe.items), arms=arms, seen=len(arms), centre=centre.tolist()), objects


def tower(env, obs, planner, mode, max_plans, save_frame, recipe):
    """compose559.tower. A named hand is bound to the block itself: stacked blocks share x and y, but not the height."""
    from unittest.mock import patch
    original, old = table.grasp, control._stack

    def stage(current, servo, roles, anchor, detail, mode, future):
        preview, parts = compose.tower_preview(current, recipe)
        detail["dependencies"] = preview

        def bound(frame, role, src, dst, attempt=0):
            arm, point, yaw, gap = original(frame, role, src, dst, attempt)
            if recipe.arms and role == "block":
                near = [(abs(p.height-src.height), c) for c, p in parts.items() if np.linalg.norm(p.xy-src.xy) < .012]
                need(near, "named hand without a block")
                near.sort()
                need(len(near) == 1 or near[1][0] > .5*float(np.mean(src.size)), "ambiguous manual arm binding")
                arm = preview["arms"][near[0][1]]
            return arm, point, yaw, gap
        with patch.object(table, "grasp", bound):
            return old(current, servo, roles, anchor, detail, mode, future)

    def intent(text):
        return table.Intent("blocks", "tower", f"put the {recipe.items[1]} block on the {recipe.items[0]} block")
    with patch.object(control, "intent", intent), patch.object(control, "block_order", lambda _: recipe.items), \
            patch.object(control, "_stack", stage):
        return control.rollout(env, obs, planner, mode, max_plans, save_frame)


def tower_stands(obs, order, mem):
    """All blocks of the chain seen or confirmed on top of each other."""
    found = coloured_blocks(obs, order)
    if any(c not in found for c in order[-1:]):
        return False
    side = float(np.mean(mem.items[order[-1]].size)) if order[-1] in mem.items else .05
    top = found[order[-1]]
    if abs(top.height/side-len(order)) > .43:
        return False
    return all(c not in found or np.linalg.norm(found[c].xy-top.xy) < .5*side for c in order)


def ready(value=None):
    f = Future()
    f.set_result(value)
    return f


def picture(obs):
    return obs.camera.depth


def changed(before, now, table_z=None):
    """Pixels whose measured depth moved by more than 12 mm. 120 pixels is a third of a 3 cm object at table range."""
    if before is None:
        return True
    ok = np.isfinite(before) & np.isfinite(now) & (before > 0) & (now > 0)
    return int((ok & (np.abs(np.where(ok, before-now, 0.)) > .012)).sum()) >= 120


def series(env, obs, planner, roles, mode, max_plans, save_frame):
    """twin_F._series. The first plan is the base's; later looks are cleaned, remembered and counted differently."""
    global _session
    if roles.source == "bowls":
        return bowl_rollout(env, obs, planner, mode, max_plans, save_frame)
    measured = motion_eval.Measured(env, obs.arms)
    notes = []
    servo = Careful(measured, notes)
    calls, looks, anchor = [], [], None
    blocks = roles.receiver == "tower"
    order = control.block_order(obs.instruction) if blocks else ()
    mem = Memory("blocks" if blocks else "other", obs.table_z)
    _session = mem if blocks else None
    limit = LOOKS if blocks else max_plans
    before, signature, last = None, None, {}
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for attempt in range(limit):
                if servo.done:
                    break
                if attempt:
                    set_down(servo, obs.table_z)
                    mem.follow(servo.log)
                    if servo.done:
                        break
                    if last.get("rejected"):
                        park(servo, obs, [np.r_[i.xy, obs.table_z+i.top] for i in mem.items.values()])
                    if servo.done:
                        break
                    obs = env.observe()
                    clean, _ = without_hands(obs, servo.posture)
                    if blocks and attempt >= 2:
                        # Beyond the base's two plans: only if this look differs from the one the last plan was made from.
                        if not changed(before, picture(clean)) or tower_stands(obs, order, mem):
                            break
                    before = picture(clean)
                    if not blocks:                  # blocks are found by colour, which no part of the robot has
                        obs = clean
                else:
                    before = picture(without_hands(obs, {})[0]) if blocks else None
                if save_frame:
                    save_frame(attempt, obs)
                trace = Stream()
                query = roles.query
                if blocks and calls and "level" in calls[-1]:
                    level = calls[-1]["level"]+int("rejected" not in calls[-1])
                    if level+1 < len(order):
                        query = f"put the {order[level+1]} block on the {order[level]} block"
                detail = dict(instruction=obs.instruction, query=query, at_step=env.steps,
                              action=roles.source, receiver=roles.receiver)
                asks = attempt < 2                  # the third look needs no model: colours and memory name every block
                future = pool.submit(twin.ground, planner, obs, query, trace) if asks else ready()
                try:
                    if blocks:
                        anchor = control._stack(obs, servo, roles, anchor, detail, mode, future)
                    else:
                        control._place(obs, servo, roles, detail, mode, future, attempt)
                except PlanningError as exc:
                    detail["rejected"] = str(exc)
                finally:
                    future.result()
                    mem.follow(servo.log)
                    detail.update(asdict(trace))
                    detail["start_ms"] = (detail.pop("started")-measured.start)*1000
                    if asks:
                        calls.append(detail)
                    else:
                        looks.append(detail)
                last = detail
                if env.steps == detail["at_step"]:
                    break
                if attempt >= 1:
                    key = (last.get("level"), last.get("rejected"))
                    if key[1] and key == signature:
                        break
                    signature = key
    finally:
        _session = None
    return dict(result=env.result(), steps=env.steps, budget=env.max_steps,
                seconds=perf_counter()-measured.start, plans=calls, moves=servo.log,
                first_move_ms=servo.log[0]["start_ms"] if servo.log else None,
                motion=measured.measurement,
                first_motion_ms=measured.measurement["ms"] if measured.measurement else None,
                relook=dict(sha=digest(), notes=mem.notes+notes, looks=looks))


# ---------------------------------------------------------------- bowls
_NUMBER = {"two": 2, "2": 2, "both": 2, "three": 3, "3": 3, "four": 4, "4": 4}


def bowl_request(text):
    """0: not a bowl-stacking sentence. 2, 3, 4: that many. -1: all bowls of the kind that are seen."""
    s = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    words = set(s.split())
    mentions = len(re.findall(r"\bbowls?\b", s))
    if not mentions or words & {"not", "never", "without", "unstack", "separate", "plate", "tray", "coaster", "basket",
                                "scale", "stand", "pad", "mat", "block", "cube"}:
        return 0
    stacks = bool(words & {"stack", "pile", "nest", "layer"}) or bool(
        re.search(r"\b(?:on top|at the (?:base|bottom)|the bottom|one (?:on|above|over) another)\b", s))
    if not stacks:
        return 0
    m = re.search(r"\bother (two|2|three|3)\b", s)
    if m:
        return _NUMBER[m[1]]+1
    m = re.search(r"\b(two|2|both|three|3|four|4) (?:\w+ ){0,3}bowls\b", s)
    if m:
        return _NUMBER[m[1]]
    # A superlative orders more than two; "each", "all" and "one on top of another" name no single pair.
    if re.search(r"\b(?:largest|biggest|smallest|each|all|every|one (?:on|above|over)|sequentially|in order)\b", s):
        return -1
    return 2 if mentions >= 2 else -1


def _cloud(obs):
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    return cloud, valid, cloud[..., 2]-obs.table_z


def rings(obs, radius=None, around=None):
    """Circles of rim points above a lower inside. Separates bowls that touch each other in the picture."""
    cloud, valid, z = _cloud(obs)
    mask = valid & (z > .004) & (z < .20)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    out, bins = [], 24
    radii = [radius] if radius else list(np.arange(.045, .0951, .005))     # a table bowl: 9 to 19 cm across, as twin_eval.score
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 150:
            continue
        pts = cloud[labels == k]
        h = pts[:, 2]-obs.table_z
        if around is not None and np.linalg.norm(pts[:, :2]-around, axis=1).min() > .03:
            continue
        for _ in range(4):
            if len(pts) < 100:
                break
            h = pts[:, 2]-obs.table_z
            top = float(np.quantile(h, .994))
            if not .024 < top < .16:
                break
            band = pts[h > top-.006, :2]
            if len(band) < 24:
                break
            use = band[np.linspace(0, len(band)-1, min(160, len(band))).astype(int)]
            lo, hi = band.min(0)-.02, band.max(0)+.02
            if np.max(hi-lo) > .6:
                break
            gx, gy = np.meshgrid(np.arange(lo[0], hi[0], .005), np.arange(lo[1], hi[1], .005))
            grid = np.stack([gx.ravel(), gy.ravel()], 1)
            d = np.linalg.norm(grid[:, None]-use[None], axis=2)
            best = None
            for r in radii:
                votes = (np.abs(d-r) < .006).sum(1)-.5*(d < r-.012).sum(1)     # rim points inside the circle speak against it
                i = int(votes.argmax())
                if best is None or votes[i] > best[0]:
                    best = (votes[i], grid[i], r)
            _, c, r = best
            for _ in range(4):              # least-squares circle on the points of this rim
                near = band[np.abs(np.linalg.norm(band-c, axis=1)-r) < .007]
                if len(near) < 20:
                    break
                v = np.linalg.lstsq(np.c_[2*near, np.ones(len(near))], (near**2).sum(1), rcond=None)[0]
                q = float(np.sqrt(max(1e-9, v[2]+v[:2] @ v[:2])))
                if not .035 < q < .115 or radius and abs(q-radius) > .008:
                    break
                c, r = v[:2], q
            near = band[np.abs(np.linalg.norm(band-c, axis=1)-r) < .007]
            ang = np.arctan2(*(near-c).T[::-1])
            seen = (np.histogram(ang, bins, (-np.pi, np.pi))[0] > 0).mean()
            dist = np.linalg.norm(pts[:, :2]-c, axis=1)
            inner = h[dist < .5*r]
            # Half of the rim in view, and an inside lower than three quarters of the rim: an open vessel.
            if seen >= .5 and len(inner) >= 12 and np.median(inner) < .75*top:
                body = pts[dist < r+.008]
                rel = (body-obs.camera.T[:3, 3]) @ obs.camera.T[:3, :3]
                px = rel @ obs.camera.K.T
                px = px[:, :2]/px[:, 2:]
                H, W = mask.shape
                box = np.r_[px.min(0), px.max(0)+1]*1000/[W, H, W, H]
                out.append(twin.Part(tuple(np.clip(box, 0, 1000).tolist()), np.asarray(c), np.asarray(c), top,
                                     np.full(2, 2*r), 0., float(r)))
            pts = pts[dist > r+.008]
    return out


def look_of(obs, p):
    """Radius, rim height and colour of the inside and of the rim. None if the middle is not open."""
    cloud, valid, z = _cloud(obs)
    r = p.rim or float(p.size.mean())/2
    d = np.linalg.norm(cloud[..., :2]-p.xy, axis=-1)
    inside = valid & (d < .5*r) & (z > -.01) & (z < p.height+.01)
    wall = valid & (d < r+.006) & (d > .8*r) & (z > p.height-.012) & (z < p.height+.01)
    if inside.sum() < 12 or wall.sum() < 12:
        return None
    if np.median(z[inside]) > .75*p.height:
        return None
    lab = cv2.cvtColor(obs.camera.rgb, cv2.COLOR_RGB2LAB).astype(float)
    return np.r_[r, p.height, np.median(lab[inside], 0), np.median(lab[wall], 0)]


def unlike(a, b):
    """0 for equal vessels, 1 is the limit: 12% in radius, 10 mm in height, 25 Lab units inside (shadow on one of them).

    The rim colour only breaks ties: a rim is one or two pixels wide and mixed with what lies behind it.
    """
    return max(abs(np.log(a[0]/b[0]))/.12, abs(a[1]-b[1])/.010, np.linalg.norm(a[2:5]-b[2:5])/25.
               )+.1*min(1., np.linalg.norm(a[5:8]-b[5:8])/40.)


def vessels(obs, extra=None):
    """Open vessels in view with their looks. extra: the same view without the hands."""
    out = []

    def add(view, p):
        if twin.score(p, "bowl", None) is None or any(np.linalg.norm(p.xy-q.xy) < .04 for q, _ in out):
            return
        f = look_of(view, p)
        if f is not None:
            out.append((p, f))
    for p in twin.parts(obs):
        add(obs, p)
    view = extra if extra is not None else obs
    for p in twin.parts(view):
        add(view, p)
    for p in rings(view):
        add(view, p)
    return out


def alike(found, count):
    """The most alike pair, and with count != 2 everything that is like it. [] when nothing is alike."""
    best = None
    for i, (p, a) in enumerate(found):
        for j in range(i):
            q, b = found[j]
            d = unlike(a, b)
            if np.linalg.norm(p.xy-q.xy) > .04 and (best is None or d < best[0]):
                best = (d, i, j)
    if best is None or best[0] > 1.:
        return []
    keep = [best[2], best[1]]
    if count != 2:
        rest = sorted((max(unlike(f, found[k][1]) for k in keep), n) for n, (_, f) in enumerate(found) if n not in keep)
        keep += [n for d, n in rest if d <= 1.]
        if count > 2:
            keep = keep[:count]
    return [found[k] for k in keep]


@dataclass
class Way:
    src: object
    dst: object
    pose: tuple             # arm, hover, yaw: what twin_eval.finish needs
    cost: float = 0.
    lean: tuple | None = None


def chain(obs, src, dst, pose):
    """The waypoints twin_eval.finish will command for a bowl."""
    arm, hover, yaw = pose
    z, xy = obs.table_z, hover[:2]
    pinch = max(.017, src.height-.022)
    goal = dst.xy+xy-src.xy
    clear = z+dst.height+pinch+.028
    return np.array([hover, np.r_[xy, z+pinch], np.r_[xy, clear], np.r_[goal, clear],
                     np.r_[goal, z+dst.height+pinch+.008], np.r_[goal, clear+.012]])


def usual(obs, servo, src, dst):
    """The base program's own approach, if the arm model accepts all of it."""
    pose = twin.approach(obs, "bowl", src, dst)
    pts = chain(obs, src, dst, pose)
    if any(servo.tried(pose[0], p, pose[2]) for p in pts):
        return None
    try:
        ok = servo_ok(pose[0], pts, pose[2], servo.env.origin[pose[0]]).all()
    except (ImportError, OSError, KeyError):
        ok = True
    return Way(src, dst, pose) if ok else None


def ways(obs, servo, src, dst, others=()):
    """Other hands and other places on the rim, best first. Every waypoint passes the arm model at one fixed inclination."""
    cloud, valid, z = _cloud(obs)
    near = valid & (z > .012)
    pts = np.c_[cloud[near][:, :2], z[near]]
    r = src.rim or float(src.size.mean())/2
    pts = pts[np.linalg.norm(pts[:, :2]-src.xy, axis=1) > r+.008]
    base = pts[np.linalg.norm(pts[:, :2]-dst.xy, axis=1) > (dst.rim or r)+.008]
    pinch = max(.017, src.height-.022)
    out = []
    high = obs.table_z+max(.107, src.height+.048)
    for arm in obs.arms:
        origin = servo.env.origin[arm]
        side = servo.env.origin[arm][:2]-dst.xy
        first = np.arctan2(side[1], side[0])
        for k in range(16):
            a = first+(k+1)//2*(-1)**k*np.pi/8
            u = np.array([np.cos(a), np.sin(a)])
            grip, yaw = src.xy+u*(r-.004), float(a-np.pi/2)
            goal = dst.xy+u*(r-.004)
            # The outer finger needs its travel beyond the rim, at both ends, lower than the pinch point.
            t = np.array([-u[1], u[0]])
            blocked = False
            for spot, cloud2, floor in ((grip, pts, pinch-.012), (goal, base, pinch+dst.height-.006)):
                rel = cloud2[:, :2]-spot
                blocked |= int(((rel @ u > .006) & (rel @ u < FINGER+.014) & (np.abs(rel @ t) < .014)
                                & (cloud2[:, 2] > floor)).sum()) >= 3
            if blocked:
                continue
            pose = (arm, np.r_[grip, high], yaw)
            line = chain(obs, src, dst, pose)
            if any(servo.tried(arm, p, yaw) for p in line):
                continue
            out.append((abs(np.angle(np.exp(1j*(a-first))))*.05+np.linalg.norm(grip-origin[:2])*.3, pose, line, arm, yaw, origin))
    if not out:
        return []
    best = []
    for lean in LEANS:
        for arm in obs.arms:
            rows = [o for o in out if o[3] == arm]
            if not rows:
                continue
            all_pts = np.concatenate([o[2] for o in rows])
            yaws = np.repeat([o[4] for o in rows], len(rows[0][2]))
            for az in ([0.] if not lean else np.arctan2(*(all_pts[2::6, :2]-rows[0][5][:2]).mean(0)[::-1])+np.array([0., .6, -.6])):
                ok = upright_ok(arm, all_pts, yaws, lean, az).reshape(len(rows), -1).all(1)
                best += [Way(src, dst, o[1], o[0]+lean, (lean, float(az)) if lean else (0., 0.)) for o, v in zip(rows, ok) if v]
        if best:
            break
    return sorted(best, key=lambda w: w.cost)


def staging(obs, radius, avoid):
    """Free table near the middle between the hands, nearest first."""
    cloud, valid, z = _cloud(obs)
    mid = np.mean([a.xyz[:2] for a in obs.arms.values()], axis=0)
    floor = cloud[valid & (np.abs(z) < .004), :2]
    high = cloud[valid & (z > .008), :2]
    if len(floor) < 200:
        return []
    from scipy.spatial import cKDTree
    ft, ht = cKDTree(floor), cKDTree(high) if len(high) else None
    gx, gy = np.meshgrid(np.arange(-.10, .101, .02), np.arange(-.02, .241, .02))
    grid = mid+np.stack([gx.ravel(), gy.ravel()], 1)
    ring = np.concatenate([[np.zeros(2)], *[f*radius*np.stack([np.cos(t := np.arange(12)*np.pi/6), np.sin(t)], 1) for f in (.5, 1.)]])
    ok = ft.query(grid[:, None]+ring[None])[0].max(1) < .012        # floor is seen under the whole footprint
    if ht is not None:
        ok &= ht.query(grid)[0] > radius+.015
    for q in avoid:
        ok &= np.linalg.norm(grid-q, axis=1) > 2*radius+.02
    cost = np.abs(grid[:, 0]-mid[0])+np.abs(grid[:, 1]-np.mean([floor[:, 1].min(), mid[1]+.15]))*.3
    return [grid[i] for i in np.argsort(np.where(ok, cost, np.inf)) if ok[i]][:6]


def next_way(obs, servo, loose, stack, detail):
    """One transfer that brings the stack forward, or None. loose: parts still alone; stack: Part or None."""
    bases = [stack] if stack is not None else loose
    best = None
    for dst in bases:
        rest = [p for p in loose if p is not dst]
        rows = []
        for src in rest:
            w = usual(obs, servo, src, dst)
            if w is None:
                options = ways(obs, servo, src, dst)
                w = options[0] if options else None
                if w is not None:
                    w.cost += .1
            if w is not None:
                rows.append(w)
        if rows:
            score = (len(rest)-len(rows), min(w.cost for w in rows)+sum(np.linalg.norm(p.xy-dst.xy) for p in rest)*.2)
            if best is None or score < best[0]:
                best = (score, min(rows, key=lambda w: (w.cost, np.linalg.norm(w.src.xy-dst.xy))))
    if best is not None and best[0][0] == 0:
        return best[1]
    if stack is None and len(loose) >= 2:
        # No bowl can serve as the receiver where it stands: bring one to the middle first.
        for src in sorted(loose, key=lambda p: min(np.linalg.norm(a.xyz[:2]-p.xy) for a in obs.arms.values())):
            rest = [p for p in loose if p is not src]
            r = src.rim or float(src.size.mean())/2
            for c in staging(obs, r, [p.xy for p in rest]):
                spot = twin.Part(src.box, c, c, 0., src.size, 0., 0.)
                there = replace(src, xy=c, cap=c)
                first = ways(obs, servo, src, spot)
                if first and all(usual(obs, servo, p, there) or ways(obs, servo, p, there) for p in rest):
                    detail["staging"] = c.round(4).tolist()
                    return first[0]
    return best[1] if best is not None else None


def bowl_rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    """Stack the bowls of one kind. First plan as twin_eval.rollout when its pair is the most alike one and in reach."""
    kind, query = "bowl", "grab one of the bowls"
    count = bowl_request(obs.instruction)
    measured = motion_eval.Measured(env, obs.arms)
    notes = []
    servo = Careful(measured, notes)
    calls, looks = [], []
    known, stack, before, last, want = None, None, None, None, count
    mem = Memory("bowls", obs.table_z)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(LOOKS):
            if servo.done:
                break
            clean = obs
            if i:
                set_down(servo, obs.table_z)
                mem.follow(servo.log)
                if not servo.done:
                    park(servo, obs, [np.r_[p.xy, obs.table_z+p.top] for p in mem.items.values()])
                if servo.done:
                    break
                obs = env.observe()
            clean, _ = without_hands(obs, servo.posture)
            if i >= 2 and not changed(before, picture(clean)):       # a third plan needs a different picture
                break
            before = picture(clean)
            if save_frame:
                save_frame(i, obs)
            trace = Stream()
            detail = dict(instruction=obs.instruction, query=query, at_step=env.steps, action=kind)
            future = pool.submit(twin.ground, planner, obs, query, trace) if not i else ready()
            try:
                if not i:
                    first_look(obs, clean, servo, mode, future, detail, count, mem)
                    known = detail.pop("_known", None)
                    stack = detail.pop("_stack", None)
                else:
                    stack = later_look(clean, servo, known, stack, want, detail, mem)
                    if stack is None:
                        break
            except PlanningError as exc:
                detail["rejected"] = str(exc)
                known = detail.pop("_known", known)
                stack = detail.pop("_stack", stack)
            finally:
                future.result()
                mem.follow(servo.log)
                for k in [k for k in detail if k.startswith("_")]:
                    detail.pop(k)
                detail.update(asdict(trace))
                detail["start_ms"] = (detail.pop("started")-measured.start)*1000
                (looks if i else calls).append(detail)
                last = detail
            if env.steps == detail["at_step"] and (i or known is None):
                break
    return dict(result=env.result(), steps=env.steps, budget=env.max_steps,
                seconds=perf_counter()-measured.start, moves=servo.log, plans=calls,
                first_move_ms=servo.log[0]["start_ms"] if servo.log else None,
                motion=measured.measurement,
                first_motion_ms=measured.measurement["ms"] if measured.measurement else None,
                measurement_sha=sha256(Path(motion_eval.__file__).read_bytes()).hexdigest(),
                controller_sha=sha256(Path(twin.__file__).read_bytes()).hexdigest(),
                relook=dict(sha=digest(), bowls=want, notes=mem.notes+notes, looks=looks))


def remember(mem, group):
    for n, (p, f) in enumerate(group):
        mem.items[f"bowl{n}"] = Item(f"bowl{n}", p.xy.copy(), 0., float(p.height), np.asarray(p.size, float), p.yaw,
                                     float(p.rim or p.size.mean()/2), f[2:5])


def go(obs, servo, way, hovered=None):
    if way.lean is not None and way.lean[0]:
        servo.lean[way.pose[0]] = way.lean
    if hovered is None or not same_pose(hovered, way.pose):
        servo.move(*twin._move_args(way.pose))
    if not servo.done:
        twin.finish(obs, servo, "bowl", way.src, way.dst, way.pose, 0)


def same_pose(a, b):
    return a[0] == b[0] and np.allclose(a[1], b[1], atol=1e-9) and abs(a[2]-b[2]) < 1e-9


def first_look(obs, clean, servo, mode, future, detail, count, mem):
    scene = list(twin.parts(obs))
    detail["candidates"] = [p.box for p in scene]
    found = vessels(obs, clean)
    group = alike(found, count)
    detail["alike"] = [p.box for p, _ in group]
    if group:
        remember(mem, group)
        detail["_known"] = (np.median([f for _, f in group], axis=0), group)
        members = [p for p, _ in group]
        way = None
        if len(members) == 2:
            # The order of the pair as the base program ranks it, among these two only.
            try:
                src, dst = twin.resolve(members, "bowl")
                way = usual(obs, servo, src, dst)
            except PlanningError:
                pass
        way = way or next_way(clean, servo, members, None, detail)
        need(way is not None, "no bowl in reach of either hand")
        hovered = None
        if mode == "stream":
            if way.lean is not None and way.lean[0]:
                servo.lean[way.pose[0]] = way.lean
            hovered = way.pose
            servo.move(*twin._move_args(way.pose))
        plan = future.result()
        if plan is not None and len(members) == 2 and way.lean is None:
            src, dst = twin.resolve(members, "bowl", plan.source, plan.destination)
            if src is not way.src:
                other = usual(obs, servo, src, dst)
                way = other or way
    else:
        # Nothing alike is seen. The base program's own choice is the best guess left.
        src, dst = twin.resolve(scene, "bowl")
        way = usual(obs, servo, src, dst)
        need(way is not None, "bowl out of reach")
        hovered = way.pose
        servo.move(*twin._move_args(way.pose))
        plan = future.result()
    detail.update(source=way.src.box, destination=way.dst.box, model_valid=plan is not None,
                  source_xy=way.src.xy.tolist(), receiver_xy=way.dst.xy.tolist(), hand=way.pose[0])
    detail["_stack"] = twin.Part(way.dst.box, way.dst.xy.copy(), way.dst.xy.copy(), max(way.dst.height, way.src.height),
                                 way.src.size, 0., way.src.rim)
    go(obs, servo, way, hovered)


def later_look(obs, servo, known, stack, want, detail, mem):
    """Find the bowls again, decide which stand on each other, and send the next transfer. None: nothing left to do."""
    need(known is not None, "no bowls remembered")
    model = known[0]
    r = float(model[0])
    seen = []
    for p in [*rings(obs, r), *[p for p in twin.parts(obs) if twin.score(p, "bowl", None) is not None and p.rim]]:
        if any(np.linalg.norm(p.xy-q.xy) < .035 for q in seen) or abs(np.log((p.rim or r)/r)) > .15:
            continue
        f = look_of(obs, p)
        tall = p.height > model[1]+.010        # nested bowls are higher and show the same inside
        if f is not None and np.linalg.norm(f[2:5]-model[2:5]) < 30. and (tall or abs(p.height-model[1]) < .012):
            seen.append(p)
    # A remembered bowl nobody touched, hidden by a hand or merged with something, is still where it was.
    cloud, valid, z = _cloud(obs)
    for it in mem.items.values():
        if it.moved or any(np.linalg.norm(p.xy-it.xy) < .05 for p in seen):
            continue
        d = np.linalg.norm(cloud[..., :2]-it.xy, axis=-1)
        rim = valid & (np.abs(d-it.rim) < .008) & (np.abs(z-it.height) < .006)
        if rim.sum() >= 40:                     # a fifth of a full rim at table range
            seen.append(twin.Part((0., 0., 1., 1.), it.xy.copy(), it.xy.copy(), it.height, it.size, 0., it.rim))
            mem.notes.append(dict(confirmed=it.name))
    detail["seen"] = [[*p.xy.round(4).tolist(), round(p.height, 4)] for p in seen]
    need(seen, "no bowl of the kind seen again")
    tallest = max(seen, key=lambda p: p.height)
    base = None
    if tallest.height > model[1]+.010:
        base = tallest
    elif stack is not None:
        near = [p for p in seen if np.linalg.norm(p.xy-stack.xy) < .04]
        base = near[0] if near else None
    loose = [p for p in seen if p is not base]
    if not loose:
        return None
    if base is not None and want == 2 and base.height > model[1]+.010:
        return None                             # the two named bowls stand on each other
    way = next_way(obs, servo, loose if base is not None else seen, base, detail)
    need(way is not None, "no bowl in reach of either hand")
    detail.update(source=way.src.box, destination=way.dst.box, source_xy=way.src.xy.tolist(),
                  receiver_xy=way.dst.xy.tolist(), hand=way.pose[0])
    detail["_stack"] = way.dst
    go(obs, servo, way)
    return way.dst


# ---------------------------------------------------------------- fallback loops
def fallback(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    """twin_eval.rollout: bowls go to the bowl skill, the rest runs with the careful servo and clean later looks."""
    from unittest.mock import patch
    if bowl_request(obs.instruction):
        return bowl_rollout(env, obs, planner, mode, max_plans, save_frame)
    if twin.operation(obs.instruction)[0] is None:
        return _base["fallback"](env, obs, planner, mode, max_plans, save_frame)
    box = {}

    class Servo(Careful):
        def __init__(self, measured):
            super().__init__(measured)
            box["servo"] = self

    class View:
        """The environment, except that a later look comes with the hands parked and cut out."""
        def __getattr__(self, key):
            return getattr(env, key)

        def observe(self):
            servo = box.get("servo")
            # After a plan that ran to its end the hand has retracted already; the base's next look stays as it is.
            if servo is not None and (servo.failed or holding(servo.log, env.proprio())):
                now = replace(obs, arms=env.proprio())
                set_down(servo, obs.table_z)
                park(servo, now)
                return without_hands(env.observe(), servo.posture)[0]
            return env.observe()
    with patch.object(twin, "Feedback", Servo):
        out = _base["fallback"](View(), obs, planner, mode, max_plans, save_frame)
    out["relook"] = dict(sha=digest(), notes=box["servo"].note if box else [])
    return out


class Guarded(servo_control.Servo):
    """airdive.control.Servo whose free heights, hand and wrist are checked before the first command."""
    def __init__(self, env, started, log):
        super().__init__(env, started, log)
        self.failed, self.posture, self.lean, self.note = [], {}, {}, []
        self.origin = {a: s.xyz.copy() for a, s in env.proprio().items()}

    tried = Careful.tried

    def ok(self, arm, points, yaw, lean=0., az=0.):
        try:
            return bool(upright_ok(arm, points, yaw, lean, az).all())
        except (ImportError, OSError, KeyError) as exc:
            self.note.append(dict(arm_model=type(exc).__name__))
            return True

    def reachable(self, arm, xyz, yaw):
        return self.ok(arm, xyz, yaw, *self.lean.get(arm, (0., 0.)))

    def move(self, arm, xyz, opening, yaw, phase, **kw):
        if self.done:
            return
        lean, az = self.lean.get(arm, (0., 0.))
        if phase not in ("grasp", "release", "press"):
            need(not self.tried(arm, xyz, yaw), f"{phase} already failed here")
            if not self.ok(arm, xyz, yaw, lean, az):
                self.failed.append((arm, np.array(xyz, float), float(yaw)))
                raise PlanningError(f"{phase} rejected by the arm model")
        self.posture[arm] = (float(yaw), lean, az)
        try:
            if lean:
                real = self.env
                self.env = _Leaning(real, lean, az)
                try:
                    super().move(arm, xyz, opening, yaw, phase, **kw)
                finally:
                    self.env = real
            else:
                super().move(arm, xyz, opening, yaw, phase, **kw)
        except PlanningError:
            self.failed.append((arm, np.array(xyz, float), float(yaw)))
            raise

    def approach(self, obs, action, src):
        """As in the base; if the arm model rejects it: a lower hover, another yaw, an inclined wrist, the other hand."""
        c = contact(obs, src)
        if action == "press":
            c.yaw = 0.
        near = choose_arm(obs, c.xyz)
        high = max(c.top+.095, obs.table_z+.17)
        low = max(.012, c.top-.015-obs.table_z)+obs.table_z if action == "press" else c.xyz[2]
        free = action == "press" or c.span < 1e-6
        arms = [near]+[a for a in obs.arms if a != near]
        heights = [high]+[h for h in (c.top+.075, c.top+.055) if h < high-.005]     # fingers still clear the top by 45 mm
        turns = [0.]+([np.pi/4, -np.pi/4, np.pi/2] if free else [])
        for n, (lean, side) in enumerate([(0., 0.)]+[(v, s) for v in LEANS[1:] for s in (0., .6, -.6)]):
            for arm in arms:
                o = self.origin[arm]
                az = float(np.arctan2(c.xyz[1]-o[1], c.xyz[0]-o[0]))+side if lean else 0.
                now = self.env.proprio()[arm].xyz
                for h in heights:
                    for t in turns:
                        yaw = c.yaw+t
                        rise = now[2] < h-.04
                        pts = [servo_control._at(c.xyz, h), servo_control._at(c.xyz, low)]
                        if rise:
                            pts.append(servo_control._at(now, h))
                        if any(self.tried(arm, p, yaw) for p in pts) or not self.ok(arm, pts, yaw, lean, az):
                            if not rise or now[2] < c.top+.045:
                                continue
                            # Rising on the spot is what fails. The straight way over is free: the hand is above the object's top.
                            pts, rise = pts[:2], False
                            if any(self.tried(arm, p, yaw) for p in pts) or not self.ok(arm, pts, yaw, lean, az):
                                continue
                        self.lean[arm] = (lean, az)
                        if (arm, h, t, lean) != (near, high, 0., 0.):
                            self.note.append(dict(approach=arm, height=round(float(h-obs.table_z), 3), turn=t, lean=lean))
                        c.yaw = yaw
                        if rise:
                            self.move(arm, servo_control._at(now, h), 1., yaw, "clear")
                        self.move(arm, servo_control._at(c.xyz, h), 1., yaw, "approach")
                        return arm, c, h
        raise PlanningError("no hand reaches the object")

    def finish(self, obs, plan, approach):
        """The base's finish. Its lift height is lowered when the arm model rejects it and the goal allows it."""
        arm, c, high = approach
        if plan.action in ("pick",) and not self.done:
            dest = destination(obs, plan.destination)
            p, yaw = c.xyz, c.yaw
            lift = max(high, dest[2]+.105, obs.table_z+.205)
            place = min(lift, dest[2]+max(.05, p[2]-obs.table_z+.018))
            lean, az = self.lean.get(arm, (0., 0.))
            carry = [servo_control._at(p, lift), servo_control._at(dest, lift), servo_control._at(dest, place)]
            if np.linalg.norm(dest[:2]-p[:2]) <= .76 and not self.ok(arm, carry, yaw, lean, az):
                floor = max(place, c.top+.02)
                for h in np.arange(lift-.01, floor-1e-6, -.01):
                    carry = [servo_control._at(p, h), servo_control._at(dest, h), servo_control._at(dest, place)]
                    if self.ok(arm, carry, yaw, lean, az):
                        self.note.append(dict(lift=round(float(h-obs.table_z), 3), wanted=round(float(lift-obs.table_z), 3)))
                        return self._carry(p, dest, h, place, yaw, arm, high)
                raise PlanningError("goal out of reach of this hand")
        return super().finish(obs, plan, approach)

    def _carry(self, p, dest, h, place, yaw, arm, high):
        self.move(arm, p, 1., yaw, "lower", tolerance=.004)
        self.move(arm, p, 0., yaw, "grasp", dwell=9)
        self.move(arm, servo_control._at(p, h), 0., yaw, "lift")
        self.move(arm, servo_control._at(dest, h), 0., yaw, "transport")
        self.move(arm, servo_control._at(dest, place), 0., yaw, "place")
        self.move(arm, servo_control._at(dest, place), 1., yaw, "release", dwell=7)
        up = servo_control._at(dest, max(h, place+.03))
        self.move(arm, up, 1., yaw, "retract")


class _Leaning:
    """Adds the chosen wrist inclination to the targets of the plain servo."""
    def __init__(self, env, lean, az):
        self.__dict__.update(_env=env, _lean=lean, _az=az)

    def __getattr__(self, key):
        return getattr(self._env, key)

    def step(self, target: Target):
        return self._env.step(twin.Reach(target.arm, target.xyz, target.opening, target.yaw, self._lean, self._az))


def loop(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    """airdive.control.rollout with a parked, cleaned later look, and up to four plans while something changes."""
    start = perf_counter()
    moves, calls, history = [], [], []
    servo = Guarded(env, start, moves)
    servo.env = env
    before, choice, stuck, first = None, None, False, obs
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(max(max_plans, MODEL_CALLS)):
            if servo.done or stuck:
                break
            view = obs
            if i:
                set_down(_Origin(servo), obs.table_z)
                if not servo.done:
                    park(_Origin(servo), replace(obs, arms=env.proprio()))
                if servo.done:
                    break
                obs = env.observe()
                view = without_hands(obs, servo.posture)[0]
            moved = True
            if i:
                if before is None:
                    before = picture(without_hands(first, {})[0])      # not on the clock of the first motion
                moved = changed(before, picture(view))
                before = picture(view)
                if i >= max_plans and not moved:
                    break
            if save_frame:
                save_frame(i, obs)
            trace, event = Stream(), Queue()
            result = pool.submit(planner.predict, obs.camera.rgb, obs.instruction, history[:], trace,
                                 lambda *args: event.put(args))
            result.add_done_callback(lambda _: event.put(None))
            detail = dict(at_step=env.steps, instruction=obs.instruction)
            try:
                early = None
                if mode == "stream":
                    prefix = event.get()
                    if prefix and not (result.done() and result.exception()):
                        early = servo.approach(view, *prefix)
                plan = result.result()
                if early is None:
                    early = servo.approach(view, plan.action, plan.source)
                k = len(moves)
                servo.finish(view, plan, early)
                held = any(m["phase"] == "lift" and m["aperture"] > .09 for m in moves[k:])
                released = any(m["phase"] == "release" for m in moves[k:])
                history.append(trace.text+(" released" if held and released else ""))
                detail["action"] = plan.action
            except PlanningError as exc:
                detail["rejected"] = str(exc)
                history.append(f"{trace.text[:120]} failed: {exc}")
            finally:
                other = result.exception()
                if other is not None and not isinstance(other, PlanningError):
                    raise other
                detail.update(asdict(trace))
                detail["start_ms"] = (detail.pop("started")-start)*1000
                calls.append(detail)
            same = choice == trace.text
            choice = trace.text
            # Same picture, same answer, and the last one led nowhere: nothing new can come of it.
            stuck = i >= 1 and same and not moved
    if not servo.done and hasattr(env, "home") and env.steps < env.max_steps:
        env.home()
    result = env.result()
    if type(result.get("success")) is not bool:
        raise RuntimeError("adapter did not return a boolean success")
    return dict(result=result, steps=env.steps, budget=env.max_steps, seconds=perf_counter()-start,
                first_move_ms=moves[0]["start_ms"] if moves else None, plans=calls, moves=moves,
                relook=dict(sha=digest(), notes=servo.note))


class _Origin:
    """Gives set_down and park the view of the plain servo they expect."""
    def __init__(self, servo):
        self.__dict__["servo"] = servo

    def __getattr__(self, key):
        if key == "env":
            return _Env(self.servo)
        return getattr(self.servo, key)


class _Env:
    def __init__(self, servo):
        self._servo, self.origin = servo, servo.origin

    def __getattr__(self, key):
        return getattr(self._servo.env, key)


# ---------------------------------------------------------------- install
def digest():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def install():
    """Patch the base once. Later calls change nothing."""
    if _base:
        return
    _base.update(coloured=control._coloured_blocks, centre=control._centre, series=control._series,
                 tower=compose.tower, preview=compose.tower_preview, fallback=twin.rollout, loop=servo_control.rollout)
    control._coloured_blocks = coloured_blocks
    control._centre = clear_centre
    control._series = series
    compose.tower = tower
    compose.tower_preview = tower_preview
    twin.rollout = fallback
    servo_control.rollout = loop
    try:
        robot()                                   # read the robot description before any clock runs
    except (ImportError, OSError, KeyError):
        pass


def uninstall():
    """For tests that compare with the base in one process."""
    if not _base:
        return
    control._coloured_blocks, control._centre, control._series = _base["coloured"], _base["centre"], _base["series"]
    compose.tower, compose.tower_preview = _base["tower"], _base["preview"]
    twin.rollout, servo_control.rollout = _base["fallback"], _base["loop"]
    _base.clear()
