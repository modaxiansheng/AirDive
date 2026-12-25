"""AirDive r309 RGB-D development controller for complete native sessions.

Programs are third-party task-specific controllers developed in simulation.
Report them separately from an online planner or zero-shot benchmark.
"""
from __future__ import annotations

import numpy as np
import hashlib
import json
from pathlib import Path
import re
from time import monotonic

from pyrualean import EpisodeFinished
from pyrualean.arms import ArmToolkit
from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
from metric_x5 import CalibratedX5
from metric_guard301 import CalibratedX5 as _WristX5, instrument_wrist as _count_wrist
from pyrualean.sandbox import blocked_names

from .published_bridge import PublishedBridge
from .session import UPSTREAM

_INDEX = json.loads(Path(__file__).with_name("fixed_manifest.json").read_text(encoding="utf-8"))
if _INDEX["revision"] != UPSTREAM:
    raise RuntimeError("Program and host revision mismatch")


def program_name(instruction):
    """Dispatch on language alone. Identical instructions share the same policy."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Missing task instruction")
    text = " ".join(instruction.lower().split()).removesuffix(".")
    if text in _INDEX["instructions"]:
        return _INDEX["instructions"][text]
    forms = {
        "general_pickup": r"pick up the [\w '()-]+ by \d+(?:\.\d+)? ?cm(?:, then reset the robot arm)?",
        "classify_objects_by_language": (
            r"put \w+ objects into the left basket, \w+ objects into the middle basket, "
            r"and \w+ objects into the right basket, then reset the robot arm"),
        "stack_blocks_by_language": (
            r"stack the blocks from bottom to top in the order of \w+, \w+, and \w+, "
            r"then reset the robot arm"),
        "cover_blocks": (r"cover the blocks from left to right, remember their colors, "
                         r"then uncover them in the order: \w+, \w+, and \w+"),
        "pour_by_language": (
            r"pour the liquid from the first \w+ bottle into the first \w+ bowl, "
            r"from the second \w+ bottle into the second \w+ bowl, "
            r"and from the third \w+ bottle into the third \w+ bowl\. then reset the robot arm"),
    }
    for name, pattern in forms.items():
        if re.fullmatch(pattern, text):
            return name
    raise ValueError("No approved fixed program matches the instruction")


def load_fixed(programs, instruction, segmenter=None):
    name = program_name(instruction)
    expected = _INDEX["files"][name]
    if expected["needs_masks"] and not callable(getattr(segmenter, "segment", None)):
        raise ValueError(f"{name} requires a configured segmentation client")
    data = (Path(programs) / (name + ".py")).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError("Unverified program source")
    source = data.decode("utf-8")
    if blocked_names(source):
        raise ValueError("Program rejected by upstream sandbox")
    return name, source


class _Colour:
    """Keep all metric and camera matrix buffers outside the fixed program."""
    def __init__(self, env):
        self.env = env

    def get_obs(self):
        obs = self.env.get_obs()
        return dict(state=obs["state"], instruction=obs["instruction"],
                    vision={k: {"color": v["color"]} for k, v in obs["vision"].items()})

    def step(self, action):
        _, reward, ended, info = self.env.step(action)
        return self.get_obs(), reward, ended, info

    def get_status(self):
        return self.env.get_status()

    def episode_over(self):
        return self.env.episode_over()


class _Bounded(NativeBackend):
    def __init__(self, toolkit, limit):
        super().__init__(toolkit)
        self.limit = limit
        self.calls = 0

    def execute_tool(self, name, input_dict):
        if self.calls >= self.limit or self.episode_over():
            raise EpisodeFinished("native program budget reached")
        self.calls += 1
        return super().execute_tool(name, input_dict)


def run_fixed(adapter, initial, output, *, programs, segmenter=None, max_calls=4096,
              timeout_s=520.):
    """One fresh reset, no restart on error. The caller owns adapter.close().

    programs points to a hash-pinned development copy with identified modifications.
    The caller must also bound external segmentation and simulator waits.
    """
    start = monotonic()
    name, source = load_fixed(programs, initial.instruction, segmenter)
    path = Path(output)
    path.mkdir(parents=True, exist_ok=False)
    bridge = PublishedBridge(adapter)
    if bridge.native_obs["instruction"] != initial.instruction:
        raise ValueError("Stale instruction")
    session = bridge.start(path / "native", max_calls=max_calls, timeout_s=timeout_s)
    # A command must depart from the reset target and corresponding encoder
    # feedback must depart from baseline. A repeated open-gripper hold does not count.
    initial_q={side:np.asarray(bridge.native_obs['state'][side+'_arm_joint_state'],float).copy()for side in ('left','right')}
    initial_g={side:bridge.opening_log[0][side]['native_target']for side in initial_q}
    initial_meas={side:bridge.opening_log[0][side]['measured']for side in initial_q}
    obs_times={'motion_ms':None,'nonhold_ms':None,'first_target':None,'first_feedback':None}
    motion_prefix = dict(initial={s:initial_q[s].tolist() for s in initial_q},steps=[])
    position_samples=[motion_prefix['initial']]
    original=session.env.step_joint
    ordered = None
    def measured(cmd):
        if ordered is not None:
            ordered.barrier()
        at=(monotonic()-session.start)*1000
        deltas={side:np.abs(np.asarray(cmd[side+'_arm_joint_state'])-initial_q[side]) for side in initial_q}
        grippers={side:abs(float(cmd[side+'_ee_joint_state'][0])-initial_g[side]) for side in initial_q}
        change=any(np.any(deltas[side]>=.001) or grippers[side]>=.01 for side in initial_q)
        if change and obs_times['nonhold_ms'] is None:
            obs_times.update(nonhold_ms=at,first_target=cmd)
        after=original(cmd)
        observed=(monotonic()-session.start)*1000
        if change and obs_times['motion_ms'] is None:
            for side in initial_q:
                actual=np.abs(np.asarray(after['state'][side+'_arm_joint_state'])-initial_q[side])
                g=abs(bridge.opening_log[-1][side]['measured']-initial_meas[side])
                if np.any((deltas[side]>=.001)&(actual>=.001)) or (grippers[side]>=.01 and g>=.01):
                    obs_times.update(motion_ms=observed,first_feedback=dict(side=side,delta=actual,gripper=g,step=adapter.steps))
                    print('motion_ms',round(observed,3),'step',adapter.steps,flush=True)
                    break
        received = {s:list(map(float,after['state'][s+'_arm_joint_state'])) for s in initial_q}
        position_samples.append(received)
        if obs_times['motion_ms'] is None or obs_times['first_feedback']['step'] == adapter.steps:
            sent = {s+key:list(map(float,cmd[s+key])) for s in initial_q for key in ('_arm_joint_state','_ee_joint_state')}
            motion_prefix['steps'].append(dict(step=adapter.steps,command_ms=at,feedback_ms=observed,
                                                command=sent,observed=received))
        return after
    session.env.step_joint=measured
    info = dict(feedback="client_ee_joint_state", program=name, sha256=_INDEX["files"][name]["sha256"], revision=UPSTREAM,
                segmenter=type(segmenter).__name__ if segmenter is not None else None,
                source=_INDEX["source"], mode="AirDive full RGB-D X5 candidate")
    try:
        deferred = None
        if name == "hang_mugs":
            from ordered299 import OrderedMasks
            ordered = deferred = OrderedMasks(segmenter)
            info["ordered_masks"] = ordered.audit
        elif name == "imitate_sorting_sequence":
            from defer274 import DelayedMasks
            deferred = DelayedMasks(segmenter)
            info["delayed_labels"] = deferred.audit
        toolkit = NativeToolkit(session.env, deferred if deferred is not None else segmenter,
                                path / "calibrated", colour_only=False)
        try:
            backend = _Bounded(toolkit, max_calls)
            wrist_snapshot = None
            if name in ("arrange_largest_number", "solve_equation"):
                robot = _WristX5(backend, ledger=session.ledger, primitives="no-vla")
                wrist_snapshot = _count_wrist(robot)
            else:
                robot = CalibratedX5(backend, ledger=session.ledger, primitives="no-vla")
            if deferred is not None:
                deferred.bind(robot)
            cells = ArmToolkit(robot, arm="cells", workspace=path / "cell", max_turns=1,
                               images=False, feedback="pure")

            def run_once(view):
                result = cells.execute_tool("python", {"code": source}).result
                info.update(cell=result, sandbox_flags=cells.sandbox_flags)
                return {"op": "stop"}

            try:
                summary = session.run(run_once)
            except Exception as exc:
                import sys
                if (isinstance(exc,RuntimeError) and adapter._env.unstable_envs == {0}
                        and session.env.failed and adapter.steps == session.env.steps + 1):
                    info["primitive_calls"] = backend.calls
                    exc.native_unstable = dict(ledger=[r.to_dict() for r in session.ledger.records],
                        openings=bridge.opening_report(), fixed=info, session_steps=session.env.steps,
                        elapsed_s=monotonic()-start)
                print("native diagnostic",dict(adapter_steps=adapter.steps,session_steps=session.env.steps,
                    last=[r.to_dict() for r in session.ledger.records[-3:]],cell=str(info.get('cell'))[-750:]),
                    file=sys.stderr,flush=True)
                raise
            info["primitive_calls"] = backend.calls
        finally:
            try:
                if ordered is not None:
                    ordered.close()
            finally:
                toolkit.close()
    finally:
        session.toolkit.close()
    native=adapter.result()
    if summary['steps']!=adapter.steps or summary['success'] is not native['success']:
        raise RuntimeError('Native verdict mismatch')
    if wrist_snapshot is not None:
        info["wrist_guard"] = wrist_snapshot()
    summary.update(native=native,fixed=info)
    summary['motion_prefix']=motion_prefix
    boundaries=[dict(step=0,observed=position_samples[0])]
    motion_end=0
    for record in summary['ledger']:
        if record['env_steps']:
            motion_end+=record['env_steps']
            boundaries.append(dict(step=motion_end,observed=position_samples[motion_end]))
    summary['joint_boundaries']=boundaries
    summary.update(**obs_times,
                   variant='complete-rgbd-ik-322',
                   depth_cameras=sorted(k for k,v in bridge.native_obs['vision'].items() if 'depth' in v),
                   program=name,program_sha=info['sha256'],elapsed_s=monotonic()-start,
                   cell_exception=str(info.get('cell',{}).get('exception') or '')[:400])
    return summary
