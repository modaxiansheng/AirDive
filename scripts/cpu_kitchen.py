"""CPU-only visual worker for the same RoboCasa control loop."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image

from airdive.qwen import BOX, HEADER, FrozenQwen, _send


def worker(weights):
    sys.stdout = sys.stderr
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    processor = AutoProcessor.from_pretrained(weights, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        weights, local_files_only=True, torch_dtype=torch.float32,
        attn_implementation="sdpa", use_safetensors=True).eval().requires_grad_(False)
    _send(ready=True, model=Path(weights).name, device="cpu", dtype="float32", threads=4)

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
            inputs = processor(text=[text], images=[img], return_tensors="pt")
            writer = Writer(partial + ("[" if obj else ""))
            with torch.inference_mode():
                model.generate(**inputs, do_sample=False, use_cache=True, streamer=writer,
                               max_new_tokens=28 if obj else 80,
                               stopping_criteria=[lambda ids, scores, **kw: bool(obj and writer.complete)])
            ntok += len(writer.ids)
            partial = writer.text + " "
            if obj and not writer.complete:
                break
        _send(done=True, tokens=ntok, peak_mib=0)


class CPUVisual(FrozenQwen):
    def __init__(self, weights, python, size=448):
        self.size = size
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false")
        if "AIRDIVE_DEVICE" in env:
            env["CUDA_VISIBLE_DEVICES"] = ""
        self.proc = subprocess.Popen([python, "-u", "-m", "scripts.cpu_kitchen", "--rank", str(Path(weights).resolve())],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        try:
            self.info = self._read()
            if not self.info.get("ready"):
                raise RuntimeError(f"worker failed to start: {self.info}")
        except BaseException:
            self.close()
            raise

if __name__ == "__main__":
    if sys.argv[1:2] == ["--rank"]:
        worker(sys.argv[2])
    else:
        from unittest.mock import patch
        from scripts.audit_rim import software_renderer
        from airdive_casa import evaluate
        if os.getenv("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("CPU mode requires CUDA hidden")
        software_renderer()
        with patch.object(evaluate, "FrozenQwen", CPUVisual):
            evaluate.main()
