"""The public mirror must preserve all original checkpoint bytes and paths."""
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mirror", ROOT / "get_weights.py")
mirror = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mirror)


def test_modelscope_inventory():
    catalog = json.loads((ROOT / "scripts/models.json").read_text())
    keys = set()
    for key, entry in catalog.items():
        folder = mirror.PROFILES[key]
        for item in entry["files"]:
            name = f"weights/{folder}/{item['name']}"
            size, digest = mirror.MANIFEST[name]
            assert size == item["size"] and len(bytes.fromhex(digest)) == 32
            if "sha256" in item:
                assert item["sha256"] == digest
            keys.add(name)
        keys.update(f"weights/{folder}/{file}" for file in ("LICENSE", "Notice"))
    keys.add("weights/plus/mmproj-Qwen3VL-4B-Instruct-F16.gguf")
    assert keys == set(mirror.MANIFEST)
    assert sum(size for size, _ in mirror.MANIFEST.values()) == 20_197_202_185


def test_resume_and_existing_file_safety(tmp_path, monkeypatch):
    name = "weights/plus/small.gguf"
    data = b"test-data"
    monkeypatch.setitem(mirror.MANIFEST, name, [len(data), hashlib.sha256(data).hexdigest()])
    target = tmp_path / name
    target.parent.mkdir(parents=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(data[:4])

    class Local:
        def open(self, req, timeout):
            assert req.get_header("Range") == "bytes=4-"
            response = BytesIO(data[4:])
            response.status = 206
            response.headers = {"Content-Range": "bytes 4-8/9"}
            return response

    monkeypatch.setattr(mirror, "build_opener", lambda *_: Local())
    mirror.fetch(tmp_path, name)
    assert target.read_bytes() == data and not partial.exists()
    mirror.fetch(tmp_path, name, verify=True)
    target.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="differs"):
        mirror.fetch(tmp_path, name)
    assert target.read_bytes() == b"corrupted"
