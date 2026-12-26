"""A local, frozen Qwen3-VL planner. The network boundary carries RGB and text only."""
from __future__ import annotations

import base64
import io
import json
import re
import time
from dataclasses import dataclass, field
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

from PIL import Image

PROMPT = """You operate a tabletop robot. Choose the NEXT physical action to solve the instruction in this image.
Return exactly one JSON array [action, source_bbox, destination_bbox]. Each bbox is [xmin,ymin,xmax,ymax] in normalized 0-1000 coordinates with origin at the upper left.
Use tight bounding boxes around the entire relevant object and its destination. For an open container target the opening. For a handle target only the handle.
Actions: pick (grasp then place), press (press downward), push (slide toward destination), pull (grasp and drag handle toward destination), lift (raise). For press and lift repeat the source box as the destination. Do not output explanations."""

# Grammar keeps both decoding cost and the parser's attack surface small.
GRAMMAR = r'''root ::= "[" sp action sp "," sp box sp "," sp box sp "]"
action ::= "\"" ("pick" | "press" | "push" | "pull" | "lift") "\""
box ::= "[" sp n sp "," sp n sp "," sp n sp "," sp n sp "]"
n ::= "0" | [1-9] [0-9]? [0-9]? | "1000"
sp ::= " "?'''
PREFIX = re.compile(r'^\s*\[\s*"(pick|press|push|pull|lift)"\s*,\s*(\[[0-9, ]+\])')
Box = tuple[int, int, int, int]


class PlanningError(ValueError):
    pass


def check_box(box) -> Box:
    if (not isinstance(box, list) or len(box) != 4 or
            not all(type(v) is int and 0 <= v <= 1000 for v in box) or
            box[2] <= box[0] or box[3] <= box[1]):
        raise PlanningError(f"invalid box {box}")
    return tuple(box)


@dataclass(frozen=True)
class Plan:
    action: str
    source: Box
    destination: Box


def parse(text: str) -> Plan:
    try:
        obj = json.loads(text)
        if not isinstance(obj, list) or len(obj) != 3 or not PREFIX.match(text):
            raise PlanningError(f"invalid action {text[:120]}")
        return Plan(obj[0], check_box(obj[1]), check_box(obj[2]))
    except json.JSONDecodeError as e:
        raise PlanningError(f"truncated or malformed plan {text[:120]}") from e


@dataclass
class Stream:
    started: float = field(default_factory=time.perf_counter)
    text: str = ""
    first_token_ms: float | None = None
    source_ms: float | None = None
    total_ms: float | None = None
    tokens: int = 0
    model: str = ""
    peak_mib: int | None = None


class Planner:
    def __init__(self, endpoint="http://127.0.0.1:18082", size=512, timeout=90):
        url = urlsplit(endpoint)
        if url.hostname not in ("127.0.0.1", "::1", "localhost") or url.scheme != "http":
            raise ValueError("use a local server or SSH tunnel")
        self.url = endpoint.rstrip("/") + "/v1/chat/completions"
        self.size = size
        self.timeout = timeout

    def predict(self, rgb, instruction, history, trace: Stream, source_ready=None) -> Plan:
        image = Image.fromarray(rgb)
        image.thumbnail((self.size, self.size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        image.save(buf, format="PNG", compress_level=1)
        data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        content = [{"type": "image_url", "image_url": {"url": data_uri}},
                   {"type": "text", "text": "Instruction: " + instruction +
                    ("\nPrevious attempts (use current image to check progress): " + " | ".join(history[-3:]) if history else "")}]
        payload = {"messages": [{"role": "system", "content": PROMPT},
                                {"role": "user", "content": content}],
                   "temperature": 0, "seed": 0, "max_tokens": 64, "stream": True,
                   "grammar": GRAMMAR, "cache_prompt": True, "stream_options": {"include_usage": True}}
        req = Request(self.url, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
        prefix = None
        with urlopen(req, timeout=self.timeout) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    break
                item = json.loads(raw)
                if "error" in item:
                    raise RuntimeError(item["error"])
                trace.model = item.get("model", trace.model)
                trace.tokens = (item.get("usage") or {}).get("completion_tokens", trace.tokens)
                for choice in item.get("choices", []):
                    delta = choice.get("delta", {}).get("content")
                    if not delta:
                        continue
                    now = 1000 * (time.perf_counter() - trace.started)
                    if trace.first_token_ms is None:
                        trace.first_token_ms = now
                    trace.text += delta
                    if prefix is None and (match := PREFIX.match(trace.text)):
                        prefix = match[1], check_box(json.loads(match[2]))
                        trace.source_ms = now
                        if source_ready is not None:
                            source_ready(*prefix)
        trace.total_ms = 1000 * (time.perf_counter() - trace.started)
        plan = parse(trace.text)
        if prefix != (plan.action, plan.source):
            raise PlanningError("inconsistent streamed action")
        return plan
