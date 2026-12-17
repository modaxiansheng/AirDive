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

from airdive_v2.planner import NAMES, prompt
from scripts import plus_refined as revised, plus_rules as base

OUT = Path(os.environ.get("AIRDIVE_PLUS_OUTPUT", base.ROOT/"runs/local56"))
MODEL = "Qwen3VL-4B-Instruct-Q4_K_M"
THREADS = 3
RENDER = 2


def config(_variant="live"):
    cfg = _original("live")
    h = sha256(bytes.fromhex(cfg["code"])+b"scripts/plus_local.py\0"+Path(__file__).read_bytes())
    if len(cfg["jobs"]) == 280:
        cfg["workers"] = 1
    return dict(cfg, code=h.hexdigest(), model=MODEL, device="cpu", transport="loopback",
                inference_threads=THREADS, mesa_threads=RENDER)


_original = revised.config


def scores(response):
    timing = response["timings"]
    if (response["model"] != MODEL or timing["cache_n"] != 0
            or timing["predicted_n"] != 1 or timing["prompt_n"] <= 0):
        raise ValueError("Unexpected model or cached prompt")
    alternatives = response["completion_probabilities"][0]["top_probs"]
    values = {row["token"]: row["prob"] for row in alternatives}
    if (set(values) != set(NAMES) or any(not 0 <= x <= 1 for x in values.values()) or
            not math.isclose(sum(values.values()), 1., abs_tol=1e-5)):
        raise ValueError("Expected four normalized scores")
    return dict(route=NAMES[max(values, key=values.get)], scores=values,
                prompt_tokens=timing["prompt_n"], cached_tokens=timing["cache_n"],
                model_ms=timing["prompt_ms"]+timing["predicted_ms"])


def digest_file(file):
    h = sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def server():
    binary = Path(os.environ["AIRDIVE_LLAMA_SERVER"]).resolve()
    weights = Path(os.environ["AIRDIVE_GGUF"]).resolve()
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
            "--cache-ram", "0", "--no-webui"]
    client = build_opener(ProxyHandler({}))

    def request(path, data=None):
        body = None if data is None else json.dumps(data).encode()
        req = Request(address+path, data=body, headers={"Content-Type": "application/json",
                                                       "Authorization": "Bearer "+key})
        with client.open(req, timeout=90) as reply:
            return json.load(reply)

    def predict(instruction):
        start = time.perf_counter()
        question = "<|im_start|>user\n"+prompt(instruction)+"<|im_end|>\n<|im_start|>assistant\nAnswer: ("
        data = dict(prompt=question, grammar="root ::= [ABCD]", n_predict=1, n_probs=4,
                    post_sampling_probs=True, temperature=1., min_p=0, top_p=1, top_k=4,
                    seed=2026, cache_prompt=False)
        result = scores(request("/completion", data))
        return dict(result, request_ms=1000*(time.perf_counter()-start))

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
        yield info, predict
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def worker(pipe, cfg):
    with patch.multiple(revised, directory=lambda _: OUT, config=config):
        revised.worker(pipe, "live", cfg)


def main():
    if (os.environ.get("LP_NUM_THREADS") != str(RENDER) or
            any(os.environ.get(k) != "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"))):
        raise ValueError("Expected two Mesa threads and one BLAS/OpenMP thread")
    cfg = config()
    OUT.mkdir(parents=True, exist_ok=True)
    schedule = OUT/"config.json"
    if schedule.is_file() and base.v2_results.load(schedule) != cfg:
        raise RuntimeError("Do not mix controller or model revisions")
    base.write(schedule, cfg)
    todo = []
    for job in cfg["jobs"]:
        path = OUT/(base.digest(job)+".json")
        if not path.exists() or "error" in base.v2_results.load(path):
            todo.append(job)
    if not todo:
        return
    context = get_context("spawn")
    processes, pipes = [], []
    start = time.perf_counter()
    with server() as (info, predict):
        for path in OUT.glob("start-*.json"):
            if base.v2_results.load(path)["model"] != info:
                raise RuntimeError("Runtime or weights changed")
        base.write(OUT/f"start-{time.time_ns()}.json", dict(seconds=time.perf_counter()-start,
                   model=info, remaining=len(todo)))
        try:
            for _ in range(min(cfg["workers"], len(todo))):
                parent, child = context.Pipe()
                proc = context.Process(target=worker, args=(child, cfg))
                proc.start()
                child.close()
                processes.append(proc)
                pipes.append(parent)
            revised.dispatch(pipes, todo, predict)
            for proc in processes:
                proc.join(30)
                if proc.exitcode != 0:
                    raise RuntimeError("CPU worker exited unexpectedly")
        finally:
            for pipe in pipes:
                pipe.close()
            for proc in processes:
                if proc.is_alive():
                    proc.terminate()
                proc.join()


if __name__ == "__main__":
    main()
