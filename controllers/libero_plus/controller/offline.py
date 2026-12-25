"""Paired CPU simulation and one local, frozen GGUF text ranker. No GPU use."""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
from unittest.mock import patch
from urllib.error import URLError
from urllib.request import Request, build_opener, ProxyHandler

MODEL = "Qwen3VL-4B-Instruct-Q4_K_M"
THREADS = 3
RENDER = 2


def digest_file(file):
    h = sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def server():
    root = Path(os.environ["AIRDIVE_RUNTIME"])
    binary = root/"llama/vulkan/llama-server"
    weights = root/"model"/(MODEL+".gguf")
    info = dict(model=MODEL, device="cpu", weights_sha=digest_file(weights),
                binary_sha=digest_file(binary), ready=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)
    address = f"http://127.0.0.1:{port}"
    env = dict(os.environ, LD_LIBRARY_PATH=str(binary.parent), GGML_VK_VISIBLE_DEVICES="-1",
               VK_ICD_FILENAMES="/dev/null", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    args = [str(binary), "-m", str(weights), "--no-mmproj", "--device", "none", "-ngl", "0",
            "--host", "127.0.0.1", "--port", str(port), "--alias", MODEL, "--api-key", key,
            "-t", str(THREADS), "-tb", str(THREADS), "-c", "1024", "-np", "1",
            "--offline", "--cache-ram", "0", "--no-webui"]
    client = build_opener(ProxyHandler({}))

    def request(path, data=None):
        body = None if data is None else json.dumps(data).encode()
        req = Request(address+path, data=body, headers={"Content-Type": "application/json",
                                                       "Authorization": "Bearer "+key})
        with client.open(req, timeout=90) as reply:
            return json.load(reply)

    proc = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL)
    try:
        deadline = time.monotonic()+90
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                if request("/health").get("status") == "ok":
                    break
            except URLError:
                time.sleep(.25)
        else:
            raise RuntimeError("Local CPU ranker unavailable")
        yield info, request
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
