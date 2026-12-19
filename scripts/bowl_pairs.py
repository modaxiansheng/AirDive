"""Reproduce the six paired, model-free LIBERO-PRO bowl checks.

Run with --run NEW_DIRECTORY in the PRO simulator environment. A and B
receive independent resets. With no options this prints the fixed order.
No benchmark results, task numbers or expected views enter the controller.
"""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch


# Picked for the number of prior renders, before timing either branch.
# The first four previously rendered twice. The last two are controls.
CASES = (
    ("libero_goal_object", 1, 48),
    ("libero_spatial_swap", 5, 8),
    ("libero_goal_object", 8, 28),
    ("libero_spatial_swap", 6, 44),
    ("libero_goal_swap", 4, 22),
    ("libero_spatial_object", 9, 10),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def schedule():
    for i, (suite, task, episode) in enumerate(CASES):
        job = dict(suite=suite, task=task, episode=episode, seed=2026, variant="pro")
        uid = digest(json.dumps(job, sort_keys=True).encode())[:16]
        for side in ("AB" if i % 2 == 0 else "BA"):
            yield uid, side, job.copy()


def camera_hash(obs):
    c = obs.camera
    return digest(b"".join(a.tobytes() for a in (c.rgb, c.depth, c.K, c.T)))


def direct_rollout(env, obs):
    """Use the live preview and skill. Never request ranking or take a fallback."""
    from airdive.planner import PlanningError
    from airdive_joint import libero_overlap as dispatch
    from airdive_v3 import evaluate

    actions = []

    class Clock(evaluate.Clock):
        def step(self, action):
            raw = super().step(action)
            end = perf_counter()
            measured = raw[0]
            actions.append(dict(cmd=action.tobytes().hex(), shape=list(action.shape),
                                dtype=action.dtype.str, xyz=measured["robot0_eef_pos"].tolist(),
                                grip=measured["robot0_gripper_qpos"].tolist(), done=bool(raw[2]),
                                issued_ms=(self.last-self.start)*1000,
                                returned_ms=(end-self.start)*1000))
            return raw

    task = " ".join(obs.instruction.strip(" .").lower().split())
    clock = Clock(env, True)
    env._env.step = clock.step
    servo = evaluate.Continuation(env, clock.start, [])
    failure = None
    try:
        skill, evidence = dispatch.assess(obs, env, task)
        if skill != "bowls" or evidence.get("recovery") or env.steps:
            failure = "no direct approval"
        elif not evaluate.SKILLS[skill].handle(obs, servo, task):
            failure = "declined"
    except PlanningError as exc:
        failure = str(exc)
    success = bool(env.result()["success"])
    if (len(actions) != env.steps or env.steps > env.max_steps
            or any(a["done"] for a in actions[:-1])
            or success != bool(actions and actions[-1]["done"])):
        raise RuntimeError("Inconsistent environment termination")
    return dict(actions=actions, motion=clock.first, steps=env.steps,
                success=success, failure=failure, origin=clock.origin.tolist())


def run_one(job, side):
    from airdive.adapters import libero
    from airdive_joint import libero_pose_guard, libero_snapshot as snapshot
    from airdive_joint.bowl_reuse import approved_bowls
    from airdive_joint.runner import policy

    if side not in ("A", "B"):
        raise ValueError("Expected side A or B")
    record = dict(checkpoint={}, events=[], requests=[])
    frames = []
    start = perf_counter()
    env = libero.make(**job)

    def direct(*args, **kwargs):
        obs = env.reset()
        state = digest(env._env.get_sim_state().tobytes())
        initial = dict(vision=camera_hash(obs), state=state,
                       language=digest(obs.instruction.encode()))
        row = direct_rollout(env, obs)
        row.update(start=initial, full_s=perf_counter()-start)
        return row

    try:
        with ExitStack() as stack:
            stack.enter_context(policy("reuse-ready", record))
            stack.enter_context(approved_bowls(record, enabled=side == "B"))
            base = snapshot.original
            render = base.native_eval.overhead

            def capture(sensor, obs, **kwargs):
                t = perf_counter()
                image = render(sensor, obs, **kwargs)
                frames.append((sensor.steps, (perf_counter()-t)*1000, image))
                return image

            for module in (base.native_eval, base.view, base.groceries, base.compound):
                if module.overhead is not render:
                    raise RuntimeError("Unexpected sensor binding")
                stack.enter_context(patch.object(module, "overhead", capture))
            # Keep the regular reach guard and snapshot scope. Only the
            # innermost dispatch is restricted to the direct visual path.
            stack.enter_context(patch.object(snapshot, "_episode", direct))
            row = libero_pose_guard.episode(job, None, True, registry="transfer",
                                           dispatch="overlap")
        row.update(job=job, arm=side, cache=record.get("bowl_cache"),
                   frames=[dict(step=i, ms=t, sha=camera_hash(f)) for i, t, f in frames])
        return row
    finally:
        env.close()


def compact(row):
    """Commit to every command and feedback sample without exporting images."""
    actions = row["actions"]
    measured = [[a[k] for k in ("xyz", "grip", "done")] for a in actions]
    native = b"".join(bytes.fromhex(a["cmd"]) for a in actions)
    z = row["start"]
    frames = row["frames"]
    counters = row["cache"] or {}
    return dict(uid=row["uid"], side=row["arm"], **row["job"],
                success=int(row["success"]), steps=row["steps"], failure=row["failure"] or "",
                first_motion_ms=row["motion"], elapsed_s=row["full_s"], renders=len(frames),
                extra_views=counters.get("additional_snapshot_hits", 0),
                reused_locations=counters.get("locate_hits", 0),
                rgbd_sha256=z["vision"], state_sha256=z["state"], language_sha256=z["language"],
                overhead_sha256="|".join(f["sha"] for f in frames),
                command_sha256=digest(native),
                feedback_sha256=digest(json.dumps(measured, allow_nan=False).encode()))


def run(folder):
    import cv2
    cv2.setNumThreads(1)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/"pairs.csv").open("x", newline="") as stream:
        for index, (uid, side, job) in enumerate(schedule()):
            row = run_one(job, side)
            row["uid"] = uid
            with (folder/f"{uid}-{side}.json").open("x") as f:
                json.dump(row, f, allow_nan=False)
            data = compact(row)
            if index == 0:
                writer = csv.DictWriter(stream, fieldnames=list(data), lineterminator="\n")
                writer.writeheader()
            writer.writerow(data)
            stream.flush()
            print(uid, side, row["success"], row["motion"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, metavar="NEW_DIRECTORY")
    args = parser.parse_args()
    if args.run is not None:
        run(args.run)
    else:
        for uid, side, job in schedule():
            print(json.dumps(dict(uid=uid, side=side, job=job), sort_keys=True))


if __name__ == "__main__":
    main()
