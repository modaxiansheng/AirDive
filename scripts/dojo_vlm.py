"""Offline Qwen3.5-4B visual worker for the FrozenQwen JSON-lines protocol."""
from __future__ import annotations

import base64
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import re
import sys

from PIL import Image

from airdive.planner import PROMPT, PlanningError
from airdive.qwen import BOX, _send, boxes


GROUND = (
    "Locate the requested object in the image. For a handle, locate only the handle. "
    "Return one JSON object in an array with bbox_2d [xmin,ymin,xmax,ymax]. "
    "Use integer coordinates normalized to 0-1000 from the upper left."
)
ACTION_PREFIX = re.compile(r'^(pick|press|lift|push|pull)"\s*,\s*', re.I)
COORDINATE = re.compile(r"^(\d{1,4})\s*([,\]])\s*")


def project(decoded, size, single):
    """Publish cumulative pixels only once a delimiter fixes each coordinate."""
    if not decoded:
        return "", False
    count = 1
    if single:
        # The prompt has already supplied the opening bracket.
        text, rest = "", "[" + decoded.lstrip()
    else:
        action = ACTION_PREFIX.match(decoded)
        if not action:
            return '["', False
        text, rest = '["' + action[1].lower() + '",', decoded[action.end():]
        if action[1].lower() not in ("press", "lift"):
            count = 2
    for index in range(count):
        if index:
            if not rest:
                return text, False
            if not rest.startswith(","):
                raise PlanningError("Expected a second box")
            text += ","
            rest = rest[1:].lstrip()
        if not rest:
            return text, False
        if not rest.startswith("["):
            raise PlanningError("Expected a box")
        rest = rest[1:].lstrip()
        text += "["
        pixels = []
        for axis, extent in enumerate(size * 2):
            match = COORDINATE.match(rest)
            if not match:
                if re.fullmatch(r"\d{0,4}\s*", rest):
                    return text, False
                raise PlanningError("Expected an integer box coordinate")
            value = int(match[1])
            if value > 1000 or match[2] != ("]" if axis == 3 else ","):
                raise PlanningError("Invalid normalized box")
            # FrozenQwen.boxes subsequently divides by this same PNG extent.
            pixel = round(value * extent / 1000)
            if axis >= 2 and pixel <= pixels[axis-2]:
                raise PlanningError("Empty or reversed pixel box")
            pixels.append(pixel)
            text += str(pixel) + match[2]
            rest = rest[match.end():]
    return text if single else text + "]", True


class Writer:
    """Skip prompt IDs and stream stable prefixes to the control process."""
    def __init__(self, tokenizer, size, single, prior, send):
        self.tokenizer, self.size, self.single = tokenizer, size, single
        self.prior, self.send, self.text = prior, send, prior
        self.ids = []
        self.prompt = True
        self.complete = self.invalid = False

    def put(self, tokens):
        if self.prompt:
            self.prompt = False
            return
        self.ids.extend(tokens.flatten().tolist())
        decoded = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        try:
            text, self.complete = project(decoded, self.size, self.single)
        except PlanningError:
            # Leave the current box open. The caller drains done before retrying.
            self.invalid = True
            return
        if text and self.prior + text != self.text:
            self.text = self.prior + text
            self.send(text=self.text)

    def stop(self, input_ids, scores, **kwargs):
        return self.complete or self.invalid

    def end(self):
        pass


def messages(request, obj, size):
    if obj:
        system, task, prefix = GROUND, f"Locate {obj}.", '[{"bbox_2d": ['
    else:
        system, task, prefix = PROMPT, request["instruction"], '["'
        # History came back from the client in pixels. Keep all model input
        # in the same normalized frame as the requested output.
        def normalize(match):
            try:
                return json.dumps(next(boxes(match[0], *size)))
            except PlanningError:
                return "invalid box"

        if request["history"]:
            history = [BOX.sub(normalize, line) for line in request["history"][-3:]]
            task += "\nPrevious attempts: " + " | ".join(history)
    return [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": task}]}], prefix


def respond(request, processor, model, torch, send):
    image = Image.open(io.BytesIO(base64.b64decode(request["image"], validate=True))).convert("RGB")
    prior, tokens = "", 0
    for obj in request["objects"] or [None]:
        chat, prefix = messages(request, obj, image.size)
        prompt = processor.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False) + prefix
        inputs = processor(text=[prompt], images=[image], return_tensors="pt",
                           add_special_tokens=False).to("cuda")
        writer = Writer(processor.tokenizer, image.size, bool(obj), prior, send)
        with torch.inference_mode():
            model.generate(**inputs, do_sample=False, num_beams=1, use_cache=True,
                           max_new_tokens=32 if obj else 80, streamer=writer,
                           stopping_criteria=[writer.stop])
        tokens += len(writer.ids)
        if not writer.complete:
            break
        prior = writer.text + " "
    torch.cuda.synchronize()
    send(done=True, tokens=tokens, peak_mib=round(torch.cuda.max_memory_allocated() / 2**20))


def worker(weights, requests, send):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1")
    weights = Path(weights).expanduser().resolve(strict=True)
    if not weights.is_dir():
        raise ValueError("Expected a local model directory")
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU to the visual worker")
    limit = float(os.environ.get("AIRDIVE_MODEL_GIB", "10"))
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("Expected a positive finite AIRDIVE_MODEL_GIB")
    limit = min(10., limit)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., limit * 2**30 / total))
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The visual worker requires BF16 support")
    processor = AutoProcessor.from_pretrained(weights, local_files_only=True, trust_remote_code=False)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        weights, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False).to("cuda")
    send(ready=True, model=weights.name, gpu=torch.cuda.get_device_name(), dtype="bfloat16",
         allocator_limit_gib=limit)
    for line in requests:
        respond(json.loads(line), processor, model, torch, send)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m scripts.dojo_vlm <weights>")
    # Libraries may write to stdout. Only _send uses the original protocol pipe.
    with redirect_stdout(sys.stderr):
        worker(sys.argv[1], sys.stdin, _send)
