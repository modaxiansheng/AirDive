"""CPU-only, paced LIBERO dispatch with an optional observation-based bypass.

Use --registry transfer (or steady) and compare --dispatch wait with overlap
in separate output directories. Every episode requests the same CPU ranker.
On a direct dispatch its reply is a shadow measurement only. The wall clock
includes joining the worker even when the episode ends before the reply.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from airdive.adapters import libero
from airdive.planner import PlanningError
from airdive_transfer import evaluate as transfer
from airdive_v3 import bowls, compound, evaluate, groceries, view
from scripts import cpu_transfer, native_eval, steady_eval


def _language(name, text):
    """Require an explicit command and a noun/goal pair, independent of ranking."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    if (not words & {"move", "take", "put", "pick", "place", "set", "transfer", "pack",
                     "turn", "switch", "open", "close", "push", "slide"}
            or words & {"not", "never", "either", "or", "except", "without", "avoid", "instead"}
            or re.search(r"n['’]t\b", text, re.IGNORECASE)):
        return False
    if name == "groceries":
        return bool(groceries.items(text)) and "basket" in words
    if name == "bowls":
        return bowls._parse(text.replace("top of the drawer", "top of the cabinet")) is not None
    if name == "fixtures":
        return bool(("drawer" in words and words & {"open", "close"})
                    or ("stove" in words and words & {"switch", "turn", "plate"}
                        and not words & {"pan", "pot", "pots", "moka", "bowl"})
                    or ("plate" in words and "cabinet" in words and "bowl" not in words)
                    or (("bottle" in words or "cream cheese" in text)
                        and words & {"bowl", "plate", "rack", "cabinet", "drawer"}))
    if name == "compound":
        return bool((words & {"mug", "cup", "book"} and
                     words & {"plate", "microwave", "caddy", "compartment"})
                    or (words & {"pan", "moka"} and "stove" in words))
    return False


def _foreground(obs):
    """Back-project sparse valid pixels above the observed support plane."""
    camera = obs.camera
    depth = camera.depth[::2, ::2]
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
    rays = np.column_stack((2*x, 2*y, np.ones_like(x)))
    points = rays @ (camera.T[:3, :3] @ np.linalg.inv(camera.K)).T
    points = points * depth[y, x, None] + camera.T[:3, 3]
    height = points[:, 2] - obs.table_z
    return points[(height > .002) & (height < .36), :2]


def _evidence(obs, probe, clouds):
    arm, point, opening, yaw, phase = probe.args
    if (arm != "right" or point.shape != (3,) or opening != 1.
            or not np.isfinite([*point, yaw, probe.kw.get("pitch", 0.)]).all()
            or point[2] < obs.table_z + .125
            or np.linalg.norm(point - obs.arms[arm].xyz) > .95):
        return 0
    radius = .135 if phase == "align wrist" else .074
    return max(int(np.sum(np.sum((cloud-point[:2])**2, axis=1) < radius**2))
               for cloud in clouds)


def assess(obs, env, text):
    """Inspect all registered handlers on the simulator thread, without acting.

    A probe exposes no simulator object to a skill. Only the existing calibrated
    overhead renderer can acquire another view. That view is never reused after
    a movement and cannot consume the steady policy's pre-position snapshot.
    """
    proxy = SimpleNamespace(steps=env.steps, proprio=lambda: obs.arms)
    observations = [obs]
    claims, unknown, evidence = [], [], {}

    def overhead(sensor, observation):
        if sensor is not proxy:
            raise PlanningError("unexpected preview camera request")
        if len(observations) == 1:
            observations.append(native_eval.overhead(env, observation))
        return observations[1]

    with patch.object(view, "overhead", overhead), patch.object(compound, "overhead", overhead), \
            patch.object(groceries, "overhead", overhead):
        for name, skill in evaluate.SKILLS.items():
            probe = evaluate.Preview(proxy)
            try:
                if skill.handle(obs, probe, text):
                    unknown.append(name)
            except evaluate.Hover:
                claims.append((name, probe))
            except (PlanningError, np.linalg.LinAlgError):
                unknown.append(name)
    if env.steps != proxy.steps:
        raise RuntimeError("preview advanced the simulator")
    meaning = [name for name in evaluate.SKILLS if _language(name, text)]
    for name, probe in claims:
        evidence[name] = dict(phase=probe.args[-1], language=name in meaning)
    direct = None
    if len(claims) == 1 and not unknown:
        name, probe = claims[0]
        if meaning == [name]:
            try:
                samples = _evidence(obs, probe, [_foreground(o) for o in observations])
            except np.linalg.LinAlgError:
                samples = 0
            evidence[name]["support_pixels"] = samples
            if samples >= 9:
                direct = name
    return direct, dict(candidates=evidence, language_candidates=meaning,
                        uncertain=unknown, extra_view=len(observations) == 2)


def _predict(planner, instruction, start):
    sent = (perf_counter() - start)*1000
    reply = planner.predict(instruction)
    return reply, sent, (perf_counter() - start)*1000


def _hold(servo):
    """Advance exactly one v3 neutral command through the existing 20 Hz clock."""
    env = servo.env
    raw, _, done, _ = env._env.step(np.array([0.]*6 + [-1.]))
    env._raw = libero._sensors(raw, env._wrapped_images)
    env.steps += 1
    env._success = bool(done)
    servo.done = env._success or env.steps >= env.max_steps


def episode(job, planner, pace, *, registry, dispatch):
    if not pace or planner is None or dispatch not in ("overlap", "wait"):
        raise ValueError("requires paced simulation, a live CPU ranker and a dispatch mode")
    launch = perf_counter()
    env = libero.make(**job)
    try:
        obs = env.reset()
        # Same reset audit as v3. No state or digest crosses the policy boundary.
        state = sha256(env._env.get_sim_state().tobytes()).hexdigest()
        instruction = " ".join(obs.instruction.strip(" .").lower().split())
        instruction_sha = sha256(obs.instruction.encode()).hexdigest()
        moves, attempted = [], []
        selected = failure = speculative = direct = evidence = None
        checked_ms = chosen_ms = None
        holds, model_used = 0, False
        with ThreadPoolExecutor(max_workers=1) as pool:
            clock = evaluate.Clock(env, pace)
            env._env.step = clock.step
            servo = evaluate.Continuation(env, clock.start, moves)
            future = pool.submit(_predict, planner, instruction, clock.start)
            try:
                if groceries.items(instruction):
                    speculative = "uncover"
                    y = obs.arms["right"].xyz[1]
                    servo.move("right", np.array([-.315, y, obs.table_z+.29]), 1., 0.,
                               "uncover", limit=20, tolerance=.015)
                if dispatch == "overlap" and not servo.done:
                    started = perf_counter()
                    direct, evidence = assess(obs, env, instruction)
                    checked_ms = (perf_counter()-started)*1000
                if direct is not None:
                    chosen_ms = (perf_counter()-clock.start)*1000
                    attempted.append(direct)
                    before = env.steps
                    if evaluate.SKILLS[direct].handle(obs, servo, instruction):
                        selected = direct
                    elif env.steps != before:
                        failure = "incomplete skill"
                    else:
                        # A fresh camera pass can reject a preliminary match.
                        # No action took place, so fall back to ordinary ranking.
                        evidence["withdrawn"] = direct
                        direct = chosen_ms = None
                if direct is None:
                    if speculative is None and not servo.done:
                        speculative = evaluate.preposition(obs, servo, instruction)
                    while not future.done() and not servo.done:
                        _hold(servo)
                        holds += 1
                    reply, _, _ = future.result()
                    if not servo.done:
                        model_used = True
                        chosen_ms = (perf_counter()-clock.start)*1000
                        for name in evaluate.ranked(reply):
                            if servo.done:
                                break
                            attempted.append(name)
                            if name != speculative:
                                servo.pending = None
                            before = env.steps
                            if evaluate.SKILLS[name].handle(obs, servo, instruction):
                                selected = name
                                break
                            if env.steps > before:
                                failure = "incomplete skill"
                                break
                if selected is None and not failure:
                    failure = "no applicable skill"
            except PlanningError as exc:
                failure = str(exc)
                selected = attempted[-1] if attempted else None
            control_end = perf_counter()
            answer, sent_ms, ready_ms = future.result()
        t = perf_counter()
        if sum(m["steps"] for m in moves) + holds != env.steps or env.steps > env.max_steps:
            raise RuntimeError("unaccounted native steps")
        decision = "unique_rgbd_rule" if direct else "ranked" if model_used else "no_dispatch"
        return dict(registry=registry, dispatch=dispatch, decision=decision,
                    model_ran=True, model_used_for_dispatch=model_used,
                    model=answer if model_used else None, shadow_model=None if model_used else answer,
                    request_start_ms=sent_ms, model_ready_ms=ready_ms, decision_ms=chosen_ms,
                    probe_ms=checked_ms, probe=evidence, control_end_ms=(control_end-clock.start)*1000,
                    speculative=speculative, attempted=attempted, selected=selected, failure=failure,
                    holds=holds, instruction=instruction, instruction_sha=instruction_sha,
                    settled_state_sha=state, first_command_ms=moves[0]["start_ms"] if moves else None,
                    first_motion_ms=clock.first, policy_s=t-clock.start, full_s=t-launch,
                    control_hz=(len(clock.intervals)/sum(clock.intervals) if clock.intervals else None),
                    steps=env.steps, budget=env.max_steps, moves=moves, result=env.result())
    finally:
        env.close()


def fingerprint(base, registry, dispatch):
    digest = sha256(bytes.fromhex(base()))
    digest.update(f"{registry}\0{dispatch}\0".encode())
    for path in (Path(cpu_transfer.__file__), Path(__file__)):
        digest.update(path.name.encode()+b"\0"+path.read_bytes())
    return digest.hexdigest()


@contextmanager
def cpu_policy(registry, dispatch):
    skills = {"transfer": transfer.transfer_skills, "steady": steady_eval.steady_policy}
    # Apply steady's per-episode image cache around this evaluator, just as it
    # wraps the original v3 evaluator. Keep the renderer on the main thread.
    run = partial(episode, registry=registry, dispatch=dispatch)
    with patch.multiple(evaluate, episode=run, Planner=cpu_transfer.CPUPlanner), skills[registry]():
        tag = partial(fingerprint, evaluate.fingerprint, registry, dispatch)
        with patch.object(evaluate, "fingerprint", tag):
            yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--registry", required=True, choices=("transfer", "steady"))
    parser.add_argument("--dispatch", required=True, choices=("wait", "overlap"))
    args, rest = parser.parse_known_args(argv)
    if ("--mesa" not in rest or "--paced" not in rest or "--rules" in rest or
            os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1"):
        parser.error("requires --mesa --paced, CUDA_VISIBLE_DEVICES='' and LIBGL_ALWAYS_SOFTWARE=1")
    with cpu_policy(args.registry, args.dispatch), patch.object(sys, "argv", [sys.argv[0], *rest]):
        evaluate.main()


if __name__ == "__main__":
    main()
