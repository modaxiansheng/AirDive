"""Extract roles for explicit manipulation verbs, leaving all grounding to the VLM."""
from __future__ import annotations

import re


def roles(instruction, completed=0):
    """Return (operation, referring expressions). Unknown constructions go to the VLM."""
    s = " ".join(instruction.lower().replace("<", "").replace(">", "").strip(" .").split())
    s = re.sub(r"^(?:please |use (?:one|the left|the right|an?) arm to |using (?:your |the )?(?:left|right) arm,? )+", "", s)
    m = re.match(r"(?:press|click|tap) (.+)", s)
    if m:
        return "press", [m[1]]
    m = re.match(r"(?:pick up|pick|put|place|set|transfer|move|grab|take|grasp|stack|push|slide) (.+)", s)
    if not m:
        return None, []
    verb, rest = s.split(" ", 1)
    rest = re.sub("^up ", "", rest)
    two = re.split(r"(?:,? and |, then | then )(?:put|place|drop|set|transfer|move|stack) (?:it |them )?", rest, maxsplit=1)
    prep = r"(?:on top of|onto|into|inside of|inside|on|in|to|toward|towards) "
    if len(two) == 2:
        src, dst = two
        dst = re.sub("^" + prep, "", dst)
    else:
        parts = re.split(" " + prep, rest, maxsplit=1)
        if len(parts) < 2:
            return ("lift", [rest]) if verb in ("grab", "pick", "grasp") else (None, [])
        src, dst = parts
    if src.startswith("both "):
        options = src[5:].split(" and ")
        src = options[min(completed, len(options)-1)]
    if not src or not dst or src in ("it", "them"):
        return None, []
    return ("push" if verb in ("push", "slide") else "pick"), [src, dst]
