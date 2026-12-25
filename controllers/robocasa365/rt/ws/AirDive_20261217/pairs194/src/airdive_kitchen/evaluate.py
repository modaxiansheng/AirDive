"""Evaluate AirDive's kitchen geometry in the same RoboCasa wrapper and budget."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from airdive.control import Servo
from airdive.planner import PlanningError, Stream
from airdive_casa import evaluate as original
from . import policy, sensor


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    sha = sha256()
    for package in ("airdive", "airdive_casa", "airdive_kitchen"):
        for src in sorted((root/package).rglob("*.py")):
            sha.update(src.relative_to(root).as_posix().encode() + b"\0" + src.read_bytes())
    sha.update((root/"scripts/native_eval.py").read_bytes())
    return sha.hexdigest()


def ground(planner, frame, query, trace):
    try:
        return planner.predict(frame.rgb, query, [], trace).source
    except PlanningError:
        return None


def rollout(env, obs, planner, mode, max_plans):
    servo = Servo(env, env.start, [])
    detail = {"at_step": 0, "instruction": obs.instruction}
    operation, query = policy.parse(obs.instruction)
    detail.update(operation=operation, query=query)
    frame, base, basis = sensor.observe(env, obs)
    detail["camera_ms"] = 1000*(perf_counter()-env.start)
    trace = Stream()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(ground, planner, frame, query, trace)
        failure = None
        try:
            policy.execute(servo, operation, frame, base, basis, obs.instruction, future, detail)
        except PlanningError as exc:
            failure = str(exc)
        detail["model_source"] = future.result()
    detail.update(asdict(trace))
    detail["start_ms"] = 1000*(detail.pop("started")-env.start)
    moves = servo.log
    return dict(result=env.result(), steps=env.steps, budget=env.max_steps,
                seconds=perf_counter()-env.start, first_move_ms=moves[0]["start_ms"] if moves else None,
                plans=[detail], moves=moves, failure=failure, auxiliary_rgbd=True)


def main():
    with patch.object(original, "rollout", rollout), patch.object(original, "fingerprint", fingerprint):
        original.main()


if __name__ == "__main__":
    main()
