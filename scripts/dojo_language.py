"""Resolve ordered stacks and remove trailing motion clauses before grounding."""
from __future__ import annotations

import re

from airdive.language import roles as general_roles


_RESET = re.compile(
    r"(?:\s*[,.;]\s*|\s+)(?:and )?(?:then )?reset "
    r"(?:(?:the|both|your|left|right|robot(?:'s)?) )*arms?"
    r"(?: (?:back )?to (?:home|(?:the |its )?(?:initial|original|starting|home) position))?$"
)
_HEIGHT = re.compile(r" by \d+(?:\.\d+)?\s*(?:mm|cm|m|(?:milli|centi)?met(?:er|re)s?)$")
_DIRECTION = re.compile(
    r"\b(?:from )?(?:the )?(bottom|top)[ -]+to[ -]+(?:the )?(bottom|top)\b"
)
_ORDER = re.compile(r"\b(?:in )?(?:the )?(?:following )?(?:colou?r )?order(?: of)?\b")
_NOUN = re.compile(r"\b(block|cube)s?\b")


def _clean(instruction):
    text = " ".join(instruction.lower().replace("<", "").replace(">", "").split()).strip(" .!?")
    text = _RESET.sub("", text).rstrip(" ,.;")
    if re.search(r"\b(?:pick up|pick|grab|grasp) ", text):
        text = _HEIGHT.sub("", text)
    return text


def _stack_request(text):
    return bool(re.search(r"\bstack ", text) and _NOUN.search(text) and _DIRECTION.search(text))


def ordered_stack(instruction, completed=0):
    """Return the next source and support in a stack, indexed by completed placements."""
    text = _clean(instruction)
    if not _stack_request(text) or type(completed) is not int or completed < 0:
        return None
    directions = _DIRECTION.findall(text)
    if len(directions) != 1 or directions[0][0] == directions[0][1]:
        return None
    noun = _NOUN.search(text)[1]
    body = " ".join(_DIRECTION.sub(" ", text).split()).strip(" ,:;")
    if not re.match(r"^(?:please )?stack ", body):
        return None
    order = _ORDER.search(body)
    if order:
        labels = body[order.end():]
    elif ":" in body:
        labels = body.split(":", 1)[1]
    else:
        labels = body.split("stack ", 1)[1]
    objects = []
    for item in re.split(r"\s*,\s*(?:and )?| and ", labels.strip(" ,:;")):
        label = re.sub(r"^(?:the|a|an) ", "", item.strip())
        label = re.sub(rf" {noun}s?$", "", label)
        if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+){0,2}", label) or _NOUN.search(label):
            return None
        objects.append(f"{label} {noun}")
    if len(set(objects)) != len(objects) or completed + 1 >= len(objects):
        return None
    if directions[0][0] == "top":
        objects.reverse()
    return "pick", [objects[completed + 1], objects[completed]]


def roles(instruction, completed=0):
    """Keep direction words out of the generic source-to-target split."""
    text = _clean(instruction)
    if _stack_request(text):
        # Once the sequence ends, avoid treating "to top" as a new destination.
        return ordered_stack(text, completed) or (None, [])
    return general_roles(text, completed)
