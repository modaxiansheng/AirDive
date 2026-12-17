"""Optional RoboTwin controller for referring expressions and multi-step transfers.

Run with the same arguments as scripts.tick_twin and a fresh output directory.
The policy reads the instruction, RGB-D image, calibration and proprioception.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from airdive.geometry import crop
from airdive.planner import PlanningError, Stream
from scripts import motion_eval, tick_twin, twin_eval as twin, twin_table as table


def _words(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def block_order(text):
    """Read a chain of 'X on Y' relations, rejecting cycles and forks."""
    text = _words(text)
    if not re.search(r"\bstack\b", text):
        return ()
    colour = r"(red|green|blue|yellow|orange|purple|cyan|pink)"
    links = re.findall(rf"\b{colour}(?: block| cube)? (?:on|onto)(?: top of)? (?:the )?{colour}\b", text)
    above = {lower: upper for upper, lower in links}
    roots = set(above) - set(above.values())
    if len(roots) != 1 or len(above) != len(links):
        return ()
    chain = [roots.pop()]
    while chain[-1] in above:
        chain.append(above.pop(chain[-1]))
    return tuple(chain) if not above and len(chain) == len(set(chain)) else ()


def intent(text):
    """Restrict single-object primitives to language they can actually represent."""
    s = _words(text)
    words = set(s.split())
    if (words & {"handover", "simultaneously", "microphone", "shoes", "shoebox"}
            or re.search(r"\b(?:both arms|hand (?:it )?over|each arm)\b", s)):
        return None
    if "stack" in words:
        order = block_order(text)
        if len(order) >= 3:
            return table.Intent("blocks", "tower", f"put the {order[1]} block on the {order[0]} block")
        if "bowls" in words and words & {"three", "3", "four", "4"}:
            return table.Intent("bowls", "tower", "pick up a bowl and put it on another bowl")
        if words & {"three", "3", "four", "4"}:
            return None
    verbs = {"put", "place", "move", "pick", "grab", "set"}
    if words & verbs:
        if "object" in words and "stand" in words and "phone" not in words:
            return table.Intent("object", "stand", "pick up the object and put it on the stand")
        if "basket" in words and "can" not in words:
            for noun in ("bread", "object"):
                if noun in words:
                    return table.Intent("object", "basket", f"pick up the {noun} and put it in the basket")
    return table.intent(text)


def _coloured_blocks(obs, order, hints=None):
    """Find visible top faces by colour, even if a jaw joins the depth component."""
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    z = cloud[..., 2] - obs.table_z
    h, s, v = cv2.split(cv2.cvtColor(obs.camera.rgb, cv2.COLOR_RGB2HSV))
    valid &= (z > .009) & (z < .24) & (s > 65) & (v > 40)
    indices = np.digitize(h, [7, 22, 35, 86, 99, 133, 154, 171]) % 8
    palette = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")
    blocks = {}
    for colour in order:
        mask = valid & (indices == palette.index(colour))
        candidates = []
        for part in table.components(cloud, obs.camera.rgb, mask, obs.table_z):
            points = part.points
            face = points[points[:, 2] > obs.table_z+part.height-.004, :2].astype(np.float32)
            if len(face) < 9:
                continue
            centre, spans, angle = cv2.minAreaRect(face)
            small, large = sorted(spans)
            if not (.016 < small <= large < .10 and large < 1.7 * small):
                continue
            side = np.mean(spans)
            if not .55*side < part.height < (len(order)+.6)*side:
                continue
            yaw = np.deg2rad((angle + 45) % 90 - 45)
            candidates.append(replace(part, xy=np.array(centre), size=np.sort(spans), yaw=float(yaw)))
        if len(candidates) == 1:
            blocks[colour] = candidates[0]
        elif candidates and hints and colour in hints:
            scores = [twin.overlap(p.box, hints[colour]) for p in candidates]
            if max(scores) > .2 and sorted(scores)[-2] < .6 * max(scores):
                blocks[colour] = candidates[int(np.argmax(scores))]
    return blocks


def next_blocks(obs, order, hints=None):
    """Find a visible support whose height agrees with its place in the chain."""
    objects = _coloured_blocks(obs, order, hints)
    for i in range(len(order)-2, -1, -1):
        lower = objects.get(order[i])
        upper = objects.get(order[i+1])
        if lower is None or upper is None:
            continue
        unit = float(upper.size.mean())
        if (.55*unit < upper.height < 1.55*unit
                and abs(lower.height / upper.height - (i+1)) < .43
                and np.linalg.norm(upper.xy-lower.xy) > unit):
            return lower, upper, i
    raise PlanningError("no distinct visible block and height-verified support")


def _centre(obs, bottom, upper):
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    xy = cloud[valid & (abs(cloud[..., 2] - obs.table_z) < .0025), :2]
    centre = (np.quantile(xy, [.04, .96], axis=0).mean(0) if len(xy) > 40
              else (bottom.xy + upper.xy) / 2)
    if np.linalg.norm(centre - upper.xy) < 1.5 * upper.size.mean():
        centre = (bottom.xy + upper.xy) / 2
    return centre


def bowls(obs, anchor=None, hint=None):
    """Prefer a central receiver so the other bowls need shorter carries."""
    visible = [p for p in twin.parts(obs) if twin.score(p, "bowl", None) is not None]
    if len(visible) < 2:
        raise PlanningError("need two distinct bowl rims")
    if anchor is None:
        def cost(item):
            return sum(np.linalg.norm(item.xy-p.xy) for p in visible)
        support = min(visible, key=cost)
    else:
        support = min(visible, key=lambda item: np.linalg.norm(item.xy-anchor))
        if np.linalg.norm(support.xy-anchor) > .45*support.size.mean():
            raise PlanningError("previous bowl support no longer visible")
    loose = [p for p in visible if np.linalg.norm(p.xy-support.xy) > .72*p.size.mean()]
    if not loose:
        raise PlanningError("no separated bowl in view")
    source = min(loose, key=lambda item: np.linalg.norm(item.xy-support.xy)
                 - .5*item.size.mean()*twin.overlap(item.box, hint))
    return support, source


def _retreat(servo, pose):
    """Do not leave the gripper blocking the stack in the next observation."""
    arm, _, yaw, _ = pose
    if not servo.done:
        # Clear the optical ray without trying to reproduce the reset wrist
        # attitude with a downward grasp pose.
        clear = pose[1].copy()
        clear[:2] += .17 * (servo.env.origin[arm][:2] - clear[:2])
        servo.move(arm, clear, 1., yaw, "clear", tolerance=.018)


def _stack(obs, servo, roles, anchor, detail, mode, future):
    if roles.source == "blocks":
        order = block_order(obs.instruction)
        try:
            support, src, level = next_blocks(obs, order)
        except PlanningError:
            plan = future.result()
            colours = re.findall(r"(\w+) block", detail["query"])
            if plan is None or len(colours) != 2:
                raise
            support, src, level = next_blocks(obs, order, dict(zip(colours, (plan.source, plan.destination))))
        detail.update(level=level, order=list(order))
        centre = support.xy
        if level == 0 and re.search(r"\bcent(?:er|re)\b", obs.instruction.lower()):
            centre = _centre(obs, support, src)
        pose = table.grasp(obs, "block", src, support)
        bottom = table.grasp(obs, "block", support, src)
        move_base = np.linalg.norm(centre-support.xy) > .025
        if not move_base:
            centre = support.xy
    else:
        support, src = bowls(obs, anchor)
        centre = support.xy
        pose = (*twin.approach(obs, "bowl", src, support), max(.017, src.height-.022))
        move_base = False
    detail.update(source=src.box, destination=support.box, source_xy=src.xy.tolist(),
                  receiver_xy=centre.tolist())
    if mode == "serial":
        future.result()
    table.hover(servo, bottom if move_base else pose)
    plan = future.result()
    detail["model_valid"] = plan is not None
    if roles.source == "bowls" and plan is not None:
        _, candidate = bowls(obs, centre, plan.source)
        if candidate.box != src.box:
            src = candidate
            pose = (*twin.approach(obs, "bowl", src, support), max(.017, src.height-.022))
            detail.update(source=src.box, source_xy=src.xy.tolist())
            table.hover(servo, pose)
    if move_base:
        table.transfer(obs, servo, support, bottom, centre, 0.)
        if servo.done:
            return centre
        table.hover(servo, bottom)
        table.hover(servo, pose)
    if not servo.done:
        table.transfer(obs, servo, src, pose, centre, support.height)
        _retreat(servo, pose)
    return centre


def _place(obs, servo, roles, detail, mode, future, attempt):
    parts = table.scene(obs, roles)
    detail["candidates"] = [p.box for p in parts]
    preview = None
    if mode == "stream":
        try:
            preview, receiver = table.resolve(obs, parts, roles)
        except PlanningError:
            pass
        else:
            table.hover(servo, table.grasp(obs, roles.source, preview, receiver, attempt))
    plan = future.result()
    src, dst = table.resolve(obs, parts, roles, plan)
    detail.update(source=src.box, destination=dst.box, model_valid=plan is not None,
                  source_xy=src.xy.tolist(), receiver_xy=dst.xy.tolist())
    pose = table.grasp(obs, roles.source, src, dst, attempt)
    if preview is not src:
        table.hover(servo, pose)
    if servo.done:
        return
    if roles.receiver == "stand":
        table.transfer(obs, servo, src, pose, dst.xy, dst.height)
        return
    # Moving a basket with its contents requires a second grasp on the rail.
    carry = re.search(r"\b(?:move|carry|take) (?:the )?basket\b", _words(obs.instruction))
    if not carry:
        table.basket(obs, servo, src, dst, pose)
        return
    table.basket(obs, servo, src, dst, pose)
    if not servo.done:
        other = next(a for a in obs.arms if a != pose[0])
        if "lift" not in obs.instruction.lower():
            table.hover(servo, pose)
            rail = dst.points[dst.points[:, 2] > obs.table_z+dst.height-.013, :2] if dst.points is not None else []
            if len(rail) < 9:
                raise PlanningError("basket handle not visible")
            _, axes = np.linalg.eigh(np.cov(rail.T))
            yaw = float(np.arctan2(*axes[::-1, 1]))
            centre = np.median(rail, axis=0)
            z = obs.table_z + dst.height
            servo.move(other, np.r_[centre, z+.045], 1., yaw, "basket approach")
            servo.move(other, np.r_[centre, z-.012], 1., yaw, "lower")
            servo.move(other, np.r_[centre, z-.012], 0., yaw, "grasp", dwell=3)
            servo.move(other, np.r_[centre, z+.11], 0., yaw, "basket lift")
        if servo.done:
            return
        state = servo.env.proprio()[other]
        if state.opening < .025:
            raise PlanningError("basket slipped before carrying")
        away = dst.xy - (servo.env.origin[other][:2] + servo.env.origin[pose[0]][:2])/2
        delta = .065*away / max(.001, np.linalg.norm(away))
        servo.move(other, state.xyz + np.r_[delta, 0.], 0., servo.log[-1]["yaw"], "carry")


def _series(env, obs, planner, roles, mode, max_plans, save_frame):
    measured = motion_eval.Measured(env, obs.arms)
    servo = twin.Feedback(measured)
    calls, anchor = [], None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for attempt in range(max_plans):
            if servo.done:
                break
            if attempt:
                obs = env.observe()
            if save_frame:
                save_frame(attempt, obs)
            trace = Stream()
            query = roles.query
            if roles.source == "blocks" and calls and "level" in calls[-1]:
                order = block_order(obs.instruction)
                level = calls[-1]["level"] + int("rejected" not in calls[-1])
                if level+1 < len(order):
                    query = f"put the {order[level+1]} block on the {order[level]} block"
            detail = dict(instruction=obs.instruction, query=query, at_step=env.steps,
                          action=roles.source, receiver=roles.receiver)
            future = pool.submit(twin.ground, planner, obs, query, trace)
            try:
                if roles.receiver == "tower":
                    anchor = _stack(obs, servo, roles, anchor, detail, mode, future)
                else:
                    _place(obs, servo, roles, detail, mode, future, attempt)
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


def policy(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    roles = intent(obs.instruction)
    args = mode, max_plans, save_frame
    if roles is None:
        route = "fallback"
        record = twin.rollout(env, obs, planner, *args)
    elif roles.receiver == "tower" or (roles.source == "object" and roles.receiver in ("stand", "basket")):
        route = f"{roles.source}:{roles.receiver}"
        record = _series(env, obs, planner, roles, *args)
    else:
        route = "tabletop"
        record = table.tabletop(env, obs, planner, roles, *args)
    record["recovery_route"] = route
    for key, module in (("controller_sha", table), ("base_controller_sha", twin),
                        ("measurement_sha", motion_eval)):
        record[key] = sha256(Path(module.__file__).read_bytes()).hexdigest()
    record["recovery_sha"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return record


def rollout(env, obs, *args, **kwargs):
    ticks = tick_twin.Ticks()
    with ticks.measure():
        record = policy(env, obs, *args, **kwargs)
    return ticks.attach(record)


def main():
    cv2.setNumThreads(1)
    with patch.object(twin.robotwin, "_action", twin.action), patch.object(twin.run, "rollout", rollout):
        twin.run.main()


if __name__ == "__main__":
    main()
