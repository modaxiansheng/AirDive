"""Portable LIBERO CPU runner. Called from quickstart.py after source verification."""
from __future__ import annotations
import concurrent.futures as futures
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import zipfile

MIRROR = "https://modelscope.ai/models/songziying/AirDive/resolve/master/"
UPSTREAM = "https://codeload.github.com/Zxy-MLlab/LIBERO-PRO/tar.gz/eafdb809426b13153aa1e4c42d6601844217dfec"
FILES = {
    "weights/Qwen3.5-4B/chat_template.jinja": [
        7756,
        "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
    ],
    "weights/Qwen3.5-4B/config.json": [
        3161,
        "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670"
    ],
    "weights/Qwen3.5-4B/merges.txt": [
        3353259,
        "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d"
    ],
    "weights/Qwen3.5-4B/model.safetensors-00001-of-00002.safetensors": [
        5329398688,
        "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61"
    ],
    "weights/Qwen3.5-4B/model.safetensors-00002-of-00002.safetensors": [
        3990429408,
        "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188"
    ],
    "weights/Qwen3.5-4B/model.safetensors.index.json": [
        76196,
        "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d"
    ],
    "weights/Qwen3.5-4B/preprocessor_config.json": [
        390,
        "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"
    ],
    "weights/Qwen3.5-4B/tokenizer.json": [
        12807982,
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    ],
    "weights/Qwen3.5-4B/tokenizer_config.json": [
        16710,
        "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8"
    ],
    "weights/Qwen3.5-4B/video_preprocessor_config.json": [
        385,
        "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13"
    ],
    "weights/Qwen3.5-4B/vocab.json": [
        6722759,
        "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003"
    ],
    "assets/LIBERO-PRO.tar.gz": [
        373880375,
        "aded841957793afc056f84e5c2a602be1199e404be7b2f46196096441dbd275f"
    ],
    "assets/libero-pro-tasks.zip": [
        827172,
        "6f08e95b1786734a0d942fd995f0803bfa85537beca0430ce1677eb6293d221b"
    ]
}


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def checked(p, row):
    if p.is_symlink() or not p.is_file() or p.stat().st_size != row[0] or digest(p) != row[1]:
        raise ValueError(f"Checksum or path mismatch. Left unchanged: {p}")
    return p


def fetch(key, dst, root, urls):
    row = FILES[key]
    if dst.resolve() != dst:
        raise ValueError(f"Unexpected symlink: {dst}")
    dst.parent.mkdir(exist_ok=True, parents=True)
    if dst.exists():
        return checked(dst, row)
    with tempfile.TemporaryDirectory(dir=dst.parent) as td:
        tmp = Path(td) / "incoming"
        for origin in (root, Path(__file__).resolve().parent):
            local = origin / key
            if local.is_file():
                shutil.copyfile(checked(local, row), tmp)
                dst.hardlink_to(checked(tmp, row))
                return dst
        for url in urls:
            try:
                print("Reading", key, "from", urlsplit(url).hostname, flush=True)
                with urlopen(Request(url, headers={"Accept-Encoding": "identity"}), timeout=30) as src:
                    if src.status != 200 or not src.geturl().startswith("https://"):
                        raise ValueError("Invalid response")
                    with tmp.open("wb") as f:
                        while b := src.read(4194304):
                            if f.tell() + len(b) > row[0]:
                                raise ValueError("Input exceeds pinned size")
                            f.write(b)
                dst.hardlink_to(checked(tmp, row))
                return dst
            except (OSError, ValueError, http.client.HTTPException) as exc:
                print("Source failed", type(exc).__name__, file=sys.stderr)
    raise RuntimeError(f"Place a verified copy at {root / key} and retry")


def assets(code, cache):
    lib = cache / "lib"
    key = "assets/LIBERO-PRO.tar.gz"
    sources = [UPSTREAM, MIRROR + key]
    if os.environ.get("AIRDIVE_MIRROR_FIRST") == "1":
        sources.reverse()
    fetch(key, lib / "LIBERO-PRO.tar.gz", cache.parent, sources)
    key = "assets/libero-pro-tasks.zip"
    archive = fetch(key, cache / "libero-pro-tasks.zip", cache.parent, [MIRROR + key])
    base = lib / "LIBERO-PRO/libero/libero"
    records = json.loads((code / "resources/libero-pro.json").read_text())
    with zipfile.ZipFile(archive) as z:
        for name in records:
            p = base / name
            if not p.resolve().is_relative_to(base) or p.resolve() != p:
                raise ValueError("Unexpected task path")
            if not p.exists():
                p.parent.mkdir(exist_ok=True, parents=True)
                with p.open("xb") as out:
                    out.write(z.read(name))
    subprocess.run([sys.executable, "-IBS", "scripts/prepare_libero.py",
                    "--root", lib, "--download"], cwd=code, check=True)


def ranker(code, cache):
    entry = json.loads((code / "scripts/models.json").read_text())["ranker"]
    def one(item):
        n = item["name"]
        key = "weights/Qwen3.5-4B/" + n
        fetch(key, cache / key, cache.parent, [
            "https://modelscope.cn/models/Qwen/Qwen3.5-4B/resolve/master/" + n,
            MIRROR + key,
            "https://huggingface.co/Qwen/Qwen3.5-4B/resolve/" + entry["revision"] + "/" + n])
    with futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(one, entry["files"]))
    return cache / "weights/Qwen3.5-4B"


def build(profile, code, cache):
    prefix = cache / profile
    spec = code / f"env/linux312-{profile}.lock"
    pin = digest(spec)
    marker = prefix / ".airdive-lock"
    if prefix.is_symlink():
        raise ValueError(f"Linked environment: {prefix}")
    if not prefix.exists():
        subprocess.run(["uv", "venv", "--no-project", "--python", "3.12", prefix], check=True)
        marker.write_text(pin + "\n")
    if not marker.is_file() or marker.read_text().strip() != pin:
        raise RuntimeError(f"Use a fresh --root. Environment has a different lock: {prefix}")
    py = prefix / "bin/python"
    base = ["uv", "pip", "install", "--python", py, "--require-hashes", "--no-deps"]
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        alternate = Path(folder) / "requirements.txt"
        alternate.write_text(spec.read_text().replace("https://download-r2.pytorch.org/",
                                                       "https://download.pytorch.org/"))
        if subprocess.run(base + ["-r", alternate]).returncode:
            subprocess.run(base + ["-r", spec], check=True)
    subprocess.run(["uv", "pip", "check", "--python", py], check=True)
    return py


def main(mode, code, cache):
    if mode not in ("physics", "cpu") or not shutil.which("uv"):
        raise SystemExit("Use physics or cpu. Install uv and add it to PATH first.")
    os.umask(0o077)
    os.environ.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    cache.mkdir(exist_ok=True, parents=True)
    assets(code, cache)
    sim = build("sim", code, cache)
    flags = ["--physics-only"]
    if mode == "cpu":
        worker = build("cpu", code, cache)
        flags = ["--model-python", worker, "--weights", ranker(code, cache)]
    run = Path(tempfile.mkdtemp(dir=cache, prefix=mode + "."))
    print("New run", run, flush=True)
    subprocess.run([sim, "-B", "-m", "scripts.live_cpu", "--assets", cache / "lib",
                    "--output", run / "records", *flags], cwd=code, check=True)
    if mode == "cpu":
        subprocess.run([sim, "-B", "-m", "scripts.public_trace", run / "records",
                        run / "comparison"], cwd=code, check=True)
    print("Verified diagnostic:", run, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
