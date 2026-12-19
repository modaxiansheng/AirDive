"""Choose one controller before motion. Route selection only sees the instruction."""
from __future__ import annotations

import json
from pathlib import Path
import re


class UnsupportedInstruction(ValueError):
    """No controller was available. This is not a scored episode."""


def select(instruction):
    """Recognise supported instruction forms conservatively, including the order."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Missing instruction")
    text = " ".join(instruction.lower().split()).removesuffix(".")
    if re.fullmatch(
            r"cover (?:the )?blocks from left to right,? (?:remember their colou?rs,? )?"
            r"then (?:uncover|reveal) them in (?:the )?order:? "
            r"(?:red|green|blue), (?:red|green|blue),? (?:and )?(?:red|green|blue)", text):
        if len(set(re.findall(r"\b(?:red|green|blue)\b", text))) == 3:
            return "cover"
    if re.fullmatch(
            r"pick up the two t[- ]shaped blocks,? (?:swap|exchange) their positions,? "
            r"and place them back with the correct orientations", text):
        return "swap"
    if re.fullmatch(
            r"(?:swap|exchange) the two blocks using the empty mat,? "
            r"(?:pressing|and press) the button after each move", text):
        return "exchange"
    return "fallback"


def _general(decide):
    class General:
        verified = 0
        reason = None

        def __init__(self, observe, record):
            self.observe = observe

        def __call__(self, view):
            command = decide(self.observe().instruction, view)
            if isinstance(command, dict) and command.get("op") == "stop":
                self.reason = "fallback requested stop"
            return command

    return General


def run(adapter, initial, output, *, planner=None, fallback=None):
    """Use once after reset. The caller owns close and external inference timeouts.

    planner is the optional cover callback. fallback(instruction, view) returns
    one typed command per turn. The same native session enforces step and call
    budgets and checks its deadline between commands. A blocked inference call
    requires its own client timeout. A controller failure never switches routes.
    """
    from . import episode

    choice = select(initial.instruction)
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    target = directory / "episode"
    runner = getattr(episode, "run_" + choice, None)
    available = callable(fallback) if choice == "fallback" else callable(runner)
    with (directory / "route.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(route=choice, instruction=initial.instruction,
                       available=available), stream, ensure_ascii=False)
    if not available:
        raise UnsupportedInstruction(f"Missing controller for {choice}")
    if choice == "fallback":
        return episode._run(adapter, initial, target, _general(fallback), 112, 520.)
    if choice == "cover":
        return runner(adapter, initial, planner, target)
    return runner(adapter, initial, target)
