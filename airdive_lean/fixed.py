"""Run a pinned PyRUA-RSI RGB program through an AirDive native joint session.

Programs are third-party task-specific controllers developed in simulation.
Report them separately from an online planner or zero-shot benchmark.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from time import monotonic

from pyrualean import EpisodeFinished
from pyrualean.arms import ArmToolkit
from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from pyrualean.sandbox import blocked_names

from .bridge import NativeBridge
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
              timeout_s=520., feedback="client_ee_joint_state"):
    """One fresh reset, no restart on error. The caller owns adapter.close().

    programs points to a separate, unmodified PyRUA_RSI/programs checkout.
    The caller must also bound external segmentation and simulator waits.
    Pass feedback="encoder" only to reproduce the earlier measured-aperture variant.
    """
    start = monotonic()
    name, source = load_fixed(programs, initial.instruction, segmenter)
    path = Path(output)
    path.mkdir(parents=True, exist_ok=False)
    bridge = NativeBridge(adapter, feedback=feedback)
    if bridge.native_obs["instruction"] != initial.instruction:
        raise ValueError("Stale instruction")
    session = bridge.start(path / "native", max_calls=max_calls, timeout_s=timeout_s)
    info = dict(feedback=bridge.feedback, program=name, sha256=_INDEX["files"][name]["sha256"], revision=UPSTREAM,
                segmenter=type(segmenter).__name__ if segmenter is not None else None,
                source=_INDEX["source"], mode="PyRUA-RSI fixed program")
    try:
        toolkit = NativeToolkit(_Colour(session.env), segmenter, path / "rgb", colour_only=True)
        try:
            backend = _Bounded(toolkit, max_calls)
            robot = RobodojoOfficialColourRobot(backend, ledger=session.ledger, primitives="no-vla")
            cells = ArmToolkit(robot, arm="cells", workspace=path / "cell", max_turns=1,
                               images=False, feedback="pure")

            def run_once(view):
                result = cells.execute_tool("python", {"code": source}).result
                info.update(cell=result, sandbox_flags=cells.sandbox_flags)
                return {"op": "stop"}

            summary = session.run(run_once)
            info["primitive_calls"] = backend.calls
        finally:
            toolkit.close()
    finally:
        session.toolkit.close()
    native = adapter.result()
    if summary["steps"] != adapter.steps or summary["success"] != native["success"]:
        raise RuntimeError("Native action count or verdict mismatch")
    summary.update(native=native, fixed=info, elapsed_s=monotonic()-start)
    with (path / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, default=lambda x: x.tolist(), allow_nan=False)
    return summary
