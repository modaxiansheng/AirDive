import json
import subprocess
from pathlib import Path
import sys
import numpy as np
import pytest

from airdive_lean.local import qwen_cpu


def test_offline_model_adapter(monkeypatch, tmp_path):
    model, vision = tmp_path / "model", tmp_path / "vision"
    model.touch()
    vision.touch()
    plan = qwen_cpu(sys.executable, model, vision)
    prompt = "order these blocks"
    schema = {"required": ["cover", "uncover"]}
    reply = {"cover": ["red", "green"], "uncover": ["green", "red"]}
    workdirs = []

    def fake(args, **opts):
        workdirs.append(Path(opts["cwd"]))
        assert args[-1] == prompt and "--offline" in args
        assert opts["check"] and opts["timeout"] == 150
        assert not opts["env"]["CUDA_VISIBLE_DEVICES"] and "SECRET" not in opts["env"]
        assert (workdirs[-1] / "head.png").is_file()
        assert json.loads((workdirs[-1] / "schema.json").read_text()) == schema
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(reply))

    monkeypatch.setenv("SECRET", "example")
    monkeypatch.setattr(subprocess, "run", fake)
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    assert plan(pixels, prompt, schema) == reply
    reply["extra"] = True
    with pytest.raises(ValueError, match="Unsupported"):
        plan(pixels, prompt, schema)
    assert all(not p.exists() for p in workdirs)
