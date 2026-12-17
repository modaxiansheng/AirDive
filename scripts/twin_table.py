"""Zero-training tabletop manipulation from language, calibrated RGB-D and arms.

The existing runner owns resets, native verdicts and action limits. The policy
only sees the public observation boundary. A speculative motion is always a
high, open approach. Grounding and contact feedback precede each transfer.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter

import cv2
import numpy as np

from airdive.geometry import choose_arm, crop
from airdive.planner import PlanningError, Stream
from scripts import twin_eval as twin


@dataclass(frozen=True)
class Intent:
    source: str
    receiver: str | None
    query: str


def intent(text):
    s = " ".join(re.sub(r"[<>]", "", text.lower()).split())
    if "clock" in s and any(v in s for v in ("click", "press", "button")):
        return Intent("clock", None, "press the alarm clock")
    if "switch" in s:
        return Intent("switch", None, "press the switch")
    if "block" in s and "stack" in s:
        # Ground the bottom block first so its support can be repositioned.
        lower, upper = ("green", "red") if re.search(r"red block on (?:the )?green", s) else ("red", "green")
        return Intent(lower, upper, f"stack the {upper} block on the {lower} block")
    if "basket" in s and re.search(r"\bcan\b", s):
        return Intent("can", "basket", "pick up the can and put it in the basket")
    if "pot" in s and re.search(r"\bcan\b", s):
        return Intent("can", "pot", "pick up the can and move it to the pot")
    for word, role, dest in (("cup", "cup", "coaster"), ("mouse", "mouse", "mat"),
                             ("phone", "phone", "stand"), ("scale", "object", "scale"),
                             ("container", "container", "plate"), ("shoe", "shoe", "mat"),
                             ("pill", "bottle", "pad"), ("stapler", "stapler", "mat")):
        if word in s and (role != "stapler" or "mat" in s or "pad" in s):
            name = {"bottle": "pill bottle", "cup": "empty cup"}.get(role, role)
            target = {"mat": "colored mat", "stand": "phone stand"}.get(dest, dest)
            return Intent(role, dest, f"pick up the {name} and put it on the {target}")
    return None


# Soft size priors, in metres, for comparing *observed* geometric components.
# No fixed scene coordinates, simulator identities or episode metadata.
PROFILE = {
    "clock": (.054, .112, .09), "switch": (.067, .084, .035),
    "cup": (.073, .085, .09), "mouse": (.052, .091, .034),
    "phone": (.065, .14, .012), "object": (.055, .078, .064),
    "container": (.076, .096, .077), "shoe": (.075, .18, .073),
    "bottle": (.044, .047, .085), "stapler": (.028, .108, .045),
    "red": (.045, .045, .045), "green": (.045, .045, .045),
    "can": (.055, .058, .102), "basket": (.16, .23, .155),
    "mat": (.133, .19, .006), "pad": (.123, .145, .007),
    "coaster": (.108, .108, .008), "stand": (.084, .137, .062),
    "scale": (.137, .177, .05), "plate": (.16, .16, .022),
    "pot": (.147, .21, .112),
}
FLAT = {"pad", "mat", "coaster"}
BLOCKS = {"red", "green"}


@dataclass
class Region(twin.Part):
    color: np.ndarray | None = None
    points: np.ndarray | None = None


def components(cloud, rgb, mask, table):
    h, w = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    for k in range(1, count):
        x, y, dx, dy, n = stats[k]
        if n < 18 or min(dx, dy) < 3 or n > .42*h*w:
            continue
        use = labels == k
        points = cloud[use]
        lo, top = np.quantile(points[:, 2], [.025, .992])
        if lo > table+.124 or top < table-.001:
            continue
        coords = np.ascontiguousarray(points[:, :2], dtype="float32")
        xy, spans, angle = cv2.minAreaRect(coords)
        size = np.sort(spans)
        if size[0] < .006 or size[1] > .47:
            continue
        yaw = np.deg2rad(angle) - (np.pi/2 if spans[0] < spans[1] else 0.)
        high = coords[points[:, 2] > top-.004]
        cap = np.median(high, axis=0)
        box = np.array([x, y, x+dx, y+dy])*1000/[w, h, w, h]
        rim = 0.
        if len(high) >= 16 and size[0] > .045 and top-table > .018:
            p = high.astype(float)
            v = np.linalg.lstsq(np.c_[2*p, np.ones(len(p))], (p*p).sum(1), rcond=None)[0]
            radial = np.linalg.norm(p-v[:2], axis=1)
            radius = np.median(radial)
            if (.023 < radius < .126 and np.median(abs(radial-radius)) < .004
                    and np.linalg.norm(np.ptp(p, axis=0)) > 1.8*radius):
                xy, rim = v[:2], float(radius)
        yield Region(tuple(box.tolist()), np.asarray(xy), cap, max(.0005, float(top-table)),
                     size, float(yaw), rim, np.median(rgb[use], axis=0), points)


def scene(obs, roles):
    camera = obs.camera
    cloud, valid = crop(camera, (0, 0, 1000, 1000))
    z = cloud[..., 2]-obs.table_z
    masks = [valid & (z > .0025) & (z < .246)]
    if roles.receiver in FLAT or roles.receiver == "plate":
        # A flush mat may sit below the physical object segmentation threshold.
        rgb = camera.rgb
        saturated = (rgb.max(2)-rgb.min(2)) > 40
        masks.extend([valid & (z > .00065) & (z < .019),
                      valid & (abs(z) < .019) & saturated])
    result = []
    for mask in masks:
        for item in components(cloud, camera.rgb, mask, obs.table_z):
            if not any(twin.overlap(item.box, r.box) > .82 for r in result):
                result.append(item)
    return result


def fit(part, role, hint):
    a, b = part.size
    h = part.height
    if role in FLAT and (h > .041 or a < .042):
        return None
    if role in BLOCKS and (a < .014 or b > .108 or h < .015):
        return None
    if role not in FLAT and role not in ("phone", "plate", "switch") and h < .012:
        return None
    if role in ("can", "bottle", "mouse", "stapler", "cup") and (a > .135 or b > .2):
        return None
    if role in ("basket", "scale", "pot", "plate") and b < .075:
        return None
    shape = abs(np.log(np.array([a, b, max(h, .002)])/PROFILE[role]))
    score = -float(shape @ [1., 1., .42 if role in FLAT else .72])
    if role in BLOCKS:
        index = 0 if role == "red" else 1
        color = part.color
        score += 4.*float(color[index]-max(np.delete(color, index)))/max(40., float(color.max()))
    if part.rim and role in ("cup", "pot", "plate"):
        score += .65
    return score + 1.8*twin.overlap(part.box, hint)


def projected(obs, box, role):
    """Fallback for a visually identified thin surface or a depth hole."""
    if box is None:
        raise PlanningError("no RGB-D region or model box for " + role)
    camera = obs.camera
    h, w = camera.depth.shape
    x, y, u, v = np.asarray(box)*[w, h, w, h]/1000
    if min(u-x, v-y) < 3 or max(u-x, v-y) > .72*max(h, w):
        raise PlanningError("implausible projected region for " + role)
    points, valid = crop(camera, box)
    heights = points[..., 2]-obs.table_z
    seen = heights[valid & (heights > .0015) & (heights < .218)]
    height = PROFILE[role][2]
    if len(seen) > 12:
        estimate = float(np.quantile(seen, .96))
        if .25*height < estimate < 2.5*height:
            height = estimate
    ray = camera.T[:3, :3] @ np.linalg.solve(camera.K, [(x+u)/2, (y+v)/2, 1.])
    if ray[2] > -.20:
        raise PlanningError("camera ray misses table")
    origin = camera.T[:3, 3]
    center = origin + ray*((obs.table_z+.65*height-origin[2])/ray[2])
    return Region(tuple(box), center[:2], center[:2], height, np.array(PROFILE[role][:2]), 0.)


def resolve(obs, parts, roles, plan=None):
    src_box, dst_box = (plan.source, plan.destination) if plan else (None, None)
    if roles.source in BLOCKS:
        # The language describes the final placement. Move its support first.
        src_box, dst_box = dst_box, src_box
    if twin.overlap(src_box, dst_box) > .6:
        dst_box = None

    def ranked(role, box):
        scores = [(fit(p, role, box), p) for p in parts]
        return [(value, p) for value, p in scores if value is not None and value > -4.5]

    def separate(a, b):
        return (a is not b and twin.overlap(a.box, b.box) < .45
                and np.linalg.norm(a.xy-b.xy) > .045)

    sources = ranked(roles.source, src_box)
    if not sources:
        sources = [(-1., projected(obs, src_box, roles.source))]
    if roles.receiver is None:
        return max(sources, key=lambda t: t[0])[1], None
    targets = ranked(roles.receiver, dst_box)
    pairs = [(a+b, s, d) for a, s in sources for b, d in targets if separate(s, d)]
    if not pairs and plan is not None:
        if dst_box is not None:
            d = projected(obs, dst_box, roles.receiver)
            pairs.extend((a, s, d) for a, s in sources if separate(s, d))
        if not pairs and targets:
            s = projected(obs, src_box, roles.source)
            pairs.extend((b, s, d) for b, d in targets if separate(s, d))
    if not pairs:
        raise PlanningError("no distinct source and receiver in view")
    return max(pairs, key=lambda t: t[0])[1:]


def grasp(obs, role, src, dst, attempt=0):
    arm = choose_arm(obs, src.xy)
    xy, yaw = src.xy.copy(), src.yaw
    h = src.height
    pinch = max(.009, min(h*.51, h-.006))
    if role in ("switch", "clock"):
        xy = .65*src.cap+.35*src.xy if not attempt else src.xy
        if role == "clock":
            xy = .25*src.cap+.75*src.xy if not attempt else src.cap
        pinch = max(.006, h-.025)
    elif role in ("cup", "bottle", "can"):
        xy = .7*src.xy+.3*src.cap if not src.rim else src.xy.copy()
        yaw = 0.
    elif role == "phone":
        pinch = max(.006, .48*h)
    if role in ("cup", "container", "shoe", "object") and src.size[0] > .081:
        # A top-down pinch can grasp a thin wall even when the full object
        # exceeds the maximum opening. Carry its centre offset through release.
        outward = obs.arms[arm].xyz[:2]-src.xy
        outward /= max(np.linalg.norm(outward), .001)
        if src.rim:
            xy = src.xy + outward*(src.rim-.004)
            yaw = float(np.arctan2(outward[1], outward[0])-np.pi/2)
        else:
            transverse = np.array([-np.sin(yaw), np.cos(yaw)])
            xy = src.xy + transverse*np.copysign(src.size[0]/2-.005, transverse@outward)
        pinch = max(.014, h-.021)
    elif attempt and role not in ("clock", "switch"):
        xy = .6*src.xy+.4*src.cap
        pinch = max(.008, pinch-.004)
        if src.size[1] < 1.23*src.size[0]:
            yaw += np.pi/2
    high = obs.table_z+max(.104, h+.048)
    return arm, np.r_[xy, high], float(yaw), float(pinch)


def hover(servo, pose):
    arm, point, yaw, _ = pose
    servo.move(arm, point, 1., yaw, "approach")


def press(obs, servo, role, src, pose):
    arm, high, yaw, pinch = pose
    z = obs.table_z
    xy = high[:2]
    if role == "switch" and src.height > 1.45*src.size[0]:
        # For a standing panel, follow the short horizontal axis inwards.
        axis = np.array([-np.sin(yaw), np.cos(yaw)])
        axis *= np.sign((obs.arms[arm].xyz[:2]-xy)@axis)
        contact = src.xy + axis*(src.size[0]/2-.007)
        h = z+.60*src.height
        servo.move(arm, np.r_[contact+axis*.054, h], 0., yaw, "prepare", dwell=2)
        servo.move(arm, np.r_[contact, h], 0., yaw, "press")
        servo.move(arm, np.r_[contact+axis*.052, h], 0., yaw, "withdraw")
    else:
        servo.move(arm, np.r_[xy, z+src.height+.034], 0., yaw, "prepare", dwell=2)
        servo.move(arm, np.r_[xy, z+pinch], 0., yaw, "press")
    servo.move(arm, high, 1., yaw, "retract")


def transfer(obs, servo, src, pose, center, height, *, rotation=0., clear_extra=0.):
    arm, high, yaw, pinch = pose
    z, xy = obs.table_z, high[:2]
    c, s = np.cos(rotation), np.sin(rotation)
    goal = center + np.array([[c, -s], [s, c]]) @ (xy-src.xy)
    clear = z + max(.10, pinch+height+.037, pinch+clear_extra+.025)
    place = np.r_[goal, z+height+pinch+.005]
    servo.move(arm, np.r_[xy, z+pinch], 1., yaw, "lower", tolerance=.004)
    servo.move(arm, np.r_[xy, z+pinch], 0., yaw, "grasp", dwell=3)
    servo.move(arm, np.r_[xy, clear], 0., yaw, "lift")
    if servo.done:
        return
    if servo.env.proprio()[arm].opening < .025:
        raise PlanningError("empty lift")
    servo.move(arm, np.r_[goal, clear], 0., yaw+rotation, "transport")
    servo.move(arm, place, 0., yaw+rotation, "place", tolerance=.005)
    servo.move(arm, place, 1., yaw+rotation, "release", dwell=3)
    servo.move(arm, np.r_[goal, clear+.012], 1., yaw+rotation, "retract")


def basket(obs, servo, src, dst, pose):
    # Identify a raised rail from the visible top of the receiver.
    top, yaw = dst.cap, dst.yaw
    if dst.points is not None:
        rail = dst.points[dst.points[:, 2] > obs.table_z+dst.height-.013, :2]
        if len(rail) > 8:
            _, axes = np.linalg.eigh(np.cov(rail.T))
            yaw = float(np.arctan2(*axes[::-1, 1]))
            top = np.median(rail, axis=0)
    cross = np.array([-np.sin(yaw), np.cos(yaw)])
    side = np.copysign(1., (src.xy-dst.xy)@cross)
    center = dst.xy + side*cross*min(.04, .24*dst.size[0])
    transfer(obs, servo, src, pose, center, dst.height)
    if servo.done or "lift" not in obs.instruction.lower():
        return
    hover(servo, pose)
    other = next(arm for arm in obs.arms if arm != pose[0])
    z = obs.table_z + dst.height
    servo.move(other, np.r_[top, z+.045], 1., yaw, "basket approach")
    servo.move(other, np.r_[top, z-.012], 1., yaw, "lower")
    servo.move(other, np.r_[top, z-.012], 0., yaw, "grasp", dwell=3)
    servo.move(other, np.r_[top, z+.115], 0., yaw, "basket lift")


def finish(obs, servo, roles, src, dst, pose, attempt):
    if dst is None:
        return press(obs, servo, roles.source, src, pose)
    if roles.receiver == "basket":
        return basket(obs, servo, src, dst, pose)
    if roles.source in BLOCKS:
        # Estimate the visible table centre from its depth returns. A second
        # grasp uses the opposite arm when the blocks straddle the workspace.
        cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
        table = cloud[valid & (abs(cloud[..., 2]-obs.table_z) < .0025), :2]
        center = (np.quantile(table, [.04, .96], axis=0).mean(0) if len(table) > 40
                  else (src.xy+dst.xy)/2)
        if np.linalg.norm(center-dst.xy) < .074:
            center = (src.xy+dst.xy)/2
        if np.linalg.norm(src.xy-center) > .025:
            transfer(obs, servo, src, pose, center, 0.)
            if servo.done:
                return
            hover(servo, pose)
        else:
            center = src.xy
        second = grasp(obs, roles.receiver, dst, src, attempt)
        hover(servo, second)
        return transfer(obs, servo, dst, second, center, src.height)
    center, height, turn = dst.xy, dst.height, 0.
    if roles.receiver == "pot":
        toward = src.xy-dst.xy
        toward /= max(.001, np.linalg.norm(toward))
        center = dst.xy + toward*(dst.size[0]/2+src.size[0]/2+.018)
        height = 0.
    elif roles.receiver == "scale":
        center = .6*dst.cap+.4*dst.xy
    elif roles.source in ("shoe", "phone", "stapler") and dst.size[1] > 1.1*dst.size[0]:
        turn = (dst.yaw-src.yaw+np.pi/2) % np.pi-np.pi/2
    transfer(obs, servo, src, pose, center, height, rotation=turn)


def tabletop(env, obs, planner, roles, mode, max_plans, save_frame):
    measured = twin.motion_eval.Measured(env, obs.arms)
    servo = twin.Feedback(measured)
    calls = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for index in range(max_plans):
            if servo.done:
                break
            if index:
                obs = env.observe()
            if save_frame:
                save_frame(index, obs)
            trace = Stream()
            detail = dict(instruction=obs.instruction, query=roles.query, at_step=env.steps,
                          action=roles.source, receiver=roles.receiver)
            future = pool.submit(twin.ground, planner, obs, roles.query, trace)
            try:
                parts = scene(obs, roles)
                detail["candidates"] = [r.box for r in parts]
                preview = None
                if mode == "stream":
                    try:
                        a, b = resolve(obs, parts, roles)
                    except PlanningError:
                        pass
                    else:
                        preview = a, b
                        hover(servo, grasp(obs, roles.source, a, b, index))
                plan = future.result()
                src, dst = resolve(obs, parts, roles, plan)
                detail.update(source=src.box, destination=dst.box if dst else None,
                              model_valid=plan is not None, source_xy=src.xy.tolist(),
                              receiver_xy=dst.xy.tolist() if dst else None)
                pose = grasp(obs, roles.source, src, dst, index)
                if preview is None or preview[0] is not src or preview[1] is not dst:
                    hover(servo, pose)
                if not servo.done:
                    finish(obs, servo, roles, src, dst, pose, index)
            except PlanningError as exc:
                detail["rejected"] = str(exc)
            finally:
                future.result()
                detail.update(asdict(trace))
                detail["start_ms"] = (detail.pop("started")-measured.start)*1000
                calls.append(detail)
            if env.steps == detail["at_step"]:
                break
    return dict(result=env.result(), steps=env.steps, budget=env.max_steps,
                seconds=perf_counter()-measured.start, plans=calls, moves=servo.log,
                first_move_ms=servo.log[0]["start_ms"] if servo.log else None,
                motion=measured.measurement,
                first_motion_ms=measured.measurement["ms"] if measured.measurement else None)


def rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    roles = intent(obs.instruction)
    if roles is None:
        record = twin.rollout(env, obs, planner, mode, max_plans, save_frame)
    else:
        record = tabletop(env, obs, planner, roles, mode, max_plans, save_frame)
    record.update(controller_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                  base_controller_sha=sha256(Path(twin.__file__).read_bytes()).hexdigest(),
                  measurement_sha=sha256(Path(twin.motion_eval.__file__).read_bytes()).hexdigest())
    return record


if __name__ == "__main__":
    cv2.setNumThreads(1)
    twin.robotwin._action = twin.action
    twin.run.rollout = rollout
    twin.run.main()
