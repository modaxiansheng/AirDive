"""Independent, fixed terminal intervention. No reset, policy or simulator imports.

Call measure(native, target, bowls) once after closing the native audit and
restoring native.step, before closing the environment. Store the result in a
separate record bound to that audit. No post-terminal event earns credit.
"""
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import math
import numpy as np


RULE = dict(open_steps=12, rise_steps=10, hold_steps=10, up_command=0.75,
            gripper_command=-1., full_span_m=.08, min_open=.80,
            min_rise_m=.06, min_vertical_m=.10, min_horizontal_m=.12,
            max_drift_m=.015, drift_reference="first_hold_frame",
            predicate_window="terminal_through_final",
            clearance_window="rise_end_through_final",
            no_robot_contact="all_bowls")
CODE_SHA256 = sha256(Path(__file__).read_bytes()).hexdigest()


def _program():
    # Materialize all commands before reading any sensor or object state.
    for phase in ("open", "rise", "hold"):
        dz = RULE["up_command"] if phase == "rise" else 0.
        for _ in range(RULE[phase + "_steps"]):
            yield phase, (0., 0., dz, 0., 0., 0., RULE["gripper_command"])


PROGRAM = tuple(_program())


def _vector(v, size):
    a = np.asarray(v, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError("invalid sensor vector")
    return a.tolist()


def _masks(n, ids):
    model = n.sim.model
    parent = model.body_parentid
    if not ids or len(set(ids.values())) != len(ids) or any(not 0 < i < len(parent) for i in ids.values()):
        raise ValueError("invalid bowl identities")
    robot = set()
    fingers = set()
    objects = {k: {index} for k, index in ids.items()}
    for i in range(1, len(parent)):
        p = int(parent[i])
        name = model.body_id2name(i) or ""
        if p in robot or name.startswith(("robot0_", "gripper0_")):
            robot.add(i)
            if name.startswith("gripper") and "finger" in name.lower():
                fingers.add(i)
        for subtree in objects.values():
            if p in subtree:
                subtree.add(i)

    def geoms(bodies):
        return {j for j, b in enumerate(model.geom_bodyid) if int(b) in bodies}

    arm = geoms(robot)
    bowls = {k: geoms(v) for k, v in objects.items()}
    if not arm or len(fingers) < 2:
        raise ValueError("unverified robot geometry")
    seen = arm.copy()
    for group in bowls.values():
        if not group or not seen.isdisjoint(group):
            raise ValueError("unverified or overlapping bowl geometry")
        seen.update(group)
    return arm, bowls


def _snapshot(n, raw, target, ids, masks, step, phase, action):
    data = n.sim.data
    arm, bowls = masks
    objects = {k: _vector(data.body_xpos[i], 3) for k, i in ids.items()}
    contact = dict.fromkeys(ids, False)
    for i in range(int(data.ncon)):
        c = data.contact[i]
        a, b = int(c.geom1), int(c.geom2)
        for k, obj in bowls.items():
            if (a in arm and b in obj) or (b in arm and a in obj):
                contact[k] = True
    eef = _vector(raw["robot0_eef_pos"], 3)
    q = _vector(raw["robot0_gripper_qpos"], 2)
    span = abs(q[0] - q[1])
    xy = math.dist(eef[:2], objects[target][:2])
    z = eef[2] - objects[target][2]
    return dict(step=step, phase=phase, action=action, eef=eef, objects=objects,
                gripper=q, span_m=span, aperture=min(1., span / RULE["full_span_m"]),
                predicate=bool(n.check_success()), xy_m=xy, z_m=z,
                robot_contact=contact, clear=(z >= RULE["min_vertical_m"] or
                                               xy >= RULE["min_horizontal_m"]))


def judge(frames, target):
    """Recompute all outcomes from the compact post audit, without a simulator."""
    if len(frames) != len(PROGRAM) + 1:
        raise ValueError("incomplete diagnostic")
    start = frames[0]
    if start["step"] or start["phase"] != "terminal" or start["action"] is not None:
        raise ValueError("missing native endpoint")
    for i, (phase, action) in enumerate(PROGRAM, 1):
        f = frames[i]
        if f["step"] != i or f["phase"] != phase or tuple(f["action"]) != action:
            raise ValueError("incorrect intervention")
    end_open = RULE["open_steps"]
    end_rise = end_open + RULE["rise_steps"]
    released, withdrawn = frames[end_open], frames[end_rise]
    clear_window, hold = frames[end_rise:], frames[end_rise + 1:]
    rise = withdrawn["eef"][2] - released["eef"][2]
    opened = released["aperture"] >= RULE["min_open"]
    aperture_min = min(x["aperture"] for x in clear_window)
    predicates = [x["predicate"] for x in frames]
    maintained = all(predicates)
    names = tuple(start["objects"])
    if target not in names or any(x["objects"].keys() != start["objects"].keys()
                                  or x["robot_contact"].keys() != start["objects"].keys()
                                  for x in frames):
        raise ValueError("incomplete bowl coverage")
    contact = {k: any(x["robot_contact"][k] for x in clear_window) for k in names}

    def displacement(x, y, k):
        return math.dist(x["objects"][k], y["objects"][k])

    drift = {k: max(displacement(x, hold[0], k) for x in hold) for k in names}
    moved = {k: displacement(frames[-1], start, k) for k in names}
    peak = {k: max(displacement(x, start, k) for x in frames) for k in names}
    settled = {k: v <= RULE["max_drift_m"] for k, v in drift.items()}
    missed = []
    if not opened:
        missed.append("not_open")
    if aperture_min < RULE["min_open"]:
        missed.append("not_open_after_rise")
    if rise < RULE["min_rise_m"]:
        missed.append("inadequate_measured_rise")
    if any(contact.values()):
        missed.append("robot_contact")
    if not all(f["clear"] for f in clear_window):
        missed.append("insufficient_clearance")
    verified = not missed
    if not predicates[0]:
        stable, reason = False, "native_predicate_false"
    elif not verified:
        stable, reason = None, "withdrawal_unverified"
    elif not maintained:
        stable, reason = False, "predicate_lost"
    elif not settled[target]:
        stable, reason = False, "target_drift"
    else:
        stable, reason = True, "stable"
    return dict(opened=opened, aperture_after_open=released["aperture"],
                min_aperture_after_rise=aperture_min, rise_m=rise,
                withdrawal_m=math.dist(withdrawn["eef"], released["eef"]),
                verified_withdrawal=verified, withdrawal_failures=missed,
                contact_after_rise=contact, terminal_predicate=predicates[0],
                predicate_held=maintained, final_predicate=predicates[-1],
                hold_predicate=all(x["predicate"] for x in hold),
                first_false_step=next((i for i, p in enumerate(predicates) if not p), None),
                drift_m=drift, displacement_m=moved, peak_displacement_m=peak,
                settled=settled, stable=stable, reason=reason)


def measure(n, target, bowls):
    """Always include native failures. Return partial evidence on diagnostic error."""
    t0 = perf_counter()
    frames = []
    result = dict(kind="same_environment_post_terminal", formal_credit=0,
                  code_sha256=CODE_SHA256, rules=RULE.copy(), target=target,
                  diagnostic_steps=0, frames=frames, terminal_predicate=None,
                  verified_withdrawal=False, opened=None, rise_m=None,
                  predicate_held=None, drift_m=None, stable=None, error=None)
    try:
        names = sorted(bowls)
        if not names or len(set(names)) != len(names) or target not in names:
            raise ValueError("expected distinct bowls and a registered target")
        result["terminal_predicate"] = bool(n.check_success())
        ids = {k: int(n.env.obj_body_id[k]) for k in names}
        masks = _masks(n, ids)
        raw = n.env._get_observations()
        frames.append(_snapshot(n, raw, target, ids, masks, 0, "terminal", None))
        for i, (phase, action) in enumerate(PROGRAM, 1):
            raw, _, done, _ = n.step(np.asarray(action, dtype=float))
            result["diagnostic_steps"] = i
            f = _snapshot(n, raw, target, ids, masks, i, phase, list(action))
            frames.append(f)
            if bool(done) != f["predicate"]:
                raise ValueError("step predicate mismatch")
        result.update(judge(frames, target))
    except Exception as exc:
        result.update(reason="diagnostic_error", error=f"{type(exc).__name__}: {exc}"[:400])
        if result["terminal_predicate"] is False:
            result["stable"] = False
    result["diagnostic_s"] = perf_counter() - t0
    return result
