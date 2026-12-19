"""Optional frozen Qwen3-VL callback using an installed llama.cpp multimodal CLI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image


def qwen_cpu(executable, weights, projector, *, timeout_s=150):
    """Create a cold CPU-only callable. Files must already exist locally."""
    cli, model, vision = (Path(p).expanduser().resolve(strict=True)
                          for p in (executable, weights, projector))
    if not (cli.is_file() and os.access(cli, os.X_OK) and model.is_file() and vision.is_file()):
        raise ValueError("Expected a local executable, GGUF model and matching projection file")
    if not 0 < timeout_s <= 600:
        raise ValueError("Invalid inference timeout")

    def plan(rgb, prompt, schema):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected HWC uint8 RGB")
        with tempfile.TemporaryDirectory(prefix="airdive-vision-") as folder:
            root = Path(folder)
            Image.fromarray(rgb).save(root / "head.png")
            (root / "schema.json").write_text(json.dumps(schema, allow_nan=False))
            cmd = [str(cli), "-m", str(model), "--mmproj", str(vision), "--device", "none",
                   "--no-mmproj-offload", "--no-op-offload", "-ngl", "0", "-t", "2",
                   "-tb", "2", "--poll", "0", "--poll-batch", "0", "--offline",
                   "--no-warmup", "-c", "4096", "--temp", "0", "-s", "2026", "-n", "240",
                   "--perf", "--image", "head.png", "--json-schema-file", "schema.json",
                   "-p", prompt]
            env = dict(PATH=os.defpath, LANG="C.UTF-8", HOME=folder, TMPDIR=folder,
                       LD_LIBRARY_PATH=str(cli.parent), CUDA_VISIBLE_DEVICES="",
                       GGML_VK_VISIBLE_DEVICES="-1", VK_ICD_FILENAMES=os.devnull,
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       HF_HUB_OFFLINE="1")
            result = subprocess.run(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                    capture_output=True, check=True, timeout=timeout_s)
            answer = json.loads(result.stdout)
            if type(answer) is not dict or set(answer) != set(schema["required"]):
                raise ValueError("Unsupported model reply")
            return answer
    return plan
