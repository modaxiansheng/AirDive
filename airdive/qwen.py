"""Offline Qwen2.5-VL worker. Separate interpreters avoid simulator dependency conflicts."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from PIL import Image

from .language import roles
from .planner import Plan, PlanningError, Stream, check_box

HEADER = """You are a robot vision planner. Given the current image and task, select the next manipulation.
Output one line only: action [xmin,ymin,xmax,ymax] [xmin,ymin,xmax,ymax]
The first bounding box tightly encloses the source object, the second encloses the destination. Use pixel coordinates in the image, not percentages. For a handle, box only the handle.
Choose one action word: pick (pick and place), press (push down), lift (lift up), push (slide), pull (grasp and drag). For press or lift repeat the same box twice."""
ACTION = re.compile(r'\b(pick|press|lift|push|pull)\b', re.I)
BOX = re.compile(r'\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]')


def boxes(text, width, height):
    for match in BOX.finditer(text):
        yield check_box([round(1000 * int(v) / dim) for v, dim in
                         zip(match.groups(), (width, height, width, height))])


def _send(**item):
    print(json.dumps(item), flush=True, file=sys.__stdout__)


def worker(weights):
    sys.stdout = sys.stderr
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU to the model worker")
    # Cap just this process's CUDA allocator, without changing shared GPU settings.
    limit = float(os.environ.get("AIRDIVE_MODEL_GIB", "10"))
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., limit * 1024**3 / total))
    processor = AutoProcessor.from_pretrained(weights, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        weights, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True).eval().requires_grad_(False).to("cuda")
    _send(ready=True, model=Path(weights).name, gpu=torch.cuda.get_device_name())

    class Writer:
        def __init__(self, prefix):
            self.prefix = prefix
            self.complete = False
            self.prompt = True
            self.ids = []

        def put(self, value):
            if self.prompt:
                self.prompt = False
                return
            self.ids.extend(value.flatten().tolist())
            self.text = self.prefix + processor.tokenizer.decode(self.ids, skip_special_tokens=True)
            self.complete = bool(BOX.search(self.text[len(self.prefix)-1:]))
            _send(text=self.text)

        def end(self):
            pass

    for line in sys.stdin:
        data = json.loads(line)
        img = Image.open(io.BytesIO(base64.b64decode(data["image"]))).convert("RGB")
        # Decode a single region per referring expression. As soon as box 1
        # closes, the simulator can approach while box 2 is being grounded.
        partial = ""
        ntok = 0
        for obj in data["objects"] or [None]:
            if obj:
                header = "You are a helpful assistant."
                label = obj if obj.startswith(("the ", "a ", "an ")) else "the " + obj
                task = f"Locate {label} in this image. Output its bounding box in JSON format."
                prefix = '[{"bbox_2d": ['
            else:
                header = HEADER
                task = f"Image width {img.width}, height {img.height}. Task: {data['instruction']}"
                if data["history"]:
                    task += " Previous attempts: " + " | ".join(data["history"][-3:])
                prefix = ""
            messages = [{"role": "system", "content": header},
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": task}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefix
            inputs = processor(text=[text], images=[img], return_tensors="pt").to("cuda")
            writer = Writer(partial + ("[" if obj else ""))
            with torch.inference_mode():
                model.generate(**inputs, do_sample=False, use_cache=True, streamer=writer,
                               max_new_tokens=28 if obj else 80,
                               stopping_criteria=[lambda ids, scores, **kw: bool(obj and writer.complete)])
            ntok += len(writer.ids)
            partial = writer.text + " "
            if obj and not writer.complete:
                break
        torch.cuda.synchronize()
        _send(done=True, tokens=ntok, peak_mib=round(torch.cuda.max_memory_allocated()/2**20))


class FrozenQwen:
    def __init__(self, weights, python, size=448):
        self.size = size
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false")
        if "AIRDIVE_DEVICE" in env:
            env["CUDA_VISIBLE_DEVICES"] = env["AIRDIVE_DEVICE"]
        self.proc = subprocess.Popen([python, "-u", "-m", "airdive.qwen", str(Path(weights).resolve())],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        try:
            self.info = self._read()
            if not self.info.get("ready"):
                raise RuntimeError(f"worker failed to start: {self.info}")
        except BaseException:
            self.close()
            raise

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("local VLM worker exited, check stderr")
        return json.loads(line)

    def predict(self, rgb, instruction, history, trace: Stream, source_ready=None):
        image = Image.fromarray(rgb)
        scale = self.size / max(image.size)
        w, h = [max(28, round(x * scale / 28) * 28) for x in image.size]
        buf = io.BytesIO()
        image.resize((w, h), Image.Resampling.BICUBIC).save(buf, format="PNG", compress_level=1)
        action, objects = roles(instruction, sum(x.endswith(" released") for x in history))
        data = dict(objects=objects, image=base64.b64encode(buf.getvalue()).decode(), instruction=instruction, history=history)
        self.proc.stdin.write(json.dumps(data) + "\n")
        self.proc.stdin.flush()
        trace.model = self.info["model"]
        prefix = None
        while True:
            item = self._read()
            now = (time.perf_counter() - trace.started) * 1000
            if item.get("done"):
                trace.total_ms, trace.tokens = now, item["tokens"]
                trace.peak_mib = item["peak_mib"]
                break
            trace.text = item["text"]
            if trace.first_token_ms is None and trace.text:
                trace.first_token_ms = now
            act = action or ACTION.search(trace.text)
            if act and prefix is None and BOX.search(trace.text):
                try:
                    prefix = (action or act[1].lower(), next(boxes(trace.text, w, h)))
                except PlanningError:
                    continue  # drain response before the next request
                trace.source_ms = now
                if source_ready:
                    source_ready(*prefix)
        if prefix is None:
            raise PlanningError("unrecognized action or source box")
        found = list(boxes(trace.text, w, h))
        if len(found) == 1 and prefix[0] in ("press", "lift"):
            found.append(found[0])
        if prefix[0] == "pick" and len(found) == 2 and found[0] == found[1]:
            raise PlanningError("indistinguishable source and destination")
        if len(found) != 2 or found[0] != prefix[1]:
            raise PlanningError("expected two consistent boxes")
        return Plan(*prefix, found[1])

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(8)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(10)
        self.proc.stdout.close()


if __name__ == "__main__":
    worker(sys.argv[1])
