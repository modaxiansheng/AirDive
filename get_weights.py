"""Retrieve the public AirDive weight snapshot with full SHA-256 verification."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request


URL = "https://modelscope.ai/models/songziying/AirDive/resolve/d6a3a7baf0cad2ba226cb62f4d164ab89a587e32/"
PROFILES = {"ranker": "Qwen3.5-4B", "dojo": "Qwen3.5-4B", "plus": "plus", "vision": "vision"}
# Values contain the byte size and SHA-256 of the unmodified public file.
MANIFEST = {
    "weights/Qwen3.5-4B/LICENSE": [
        11544,
        "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a"
    ],
    "weights/Qwen3.5-4B/Notice": [
        175,
        "674555d52ddef1fe412522bd20b105726501c989d9c05cf03eb5e9ef8d50f6ae"
    ],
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
    "weights/plus/LICENSE": [
        11544,
        "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a"
    ],
    "weights/plus/Notice": [
        190,
        "49809bd772887fac9a3bbb6fc49cf4e12c021fca46bf3811828516e1ee29a4f0"
    ],
    "weights/plus/Qwen3VL-4B-Instruct-Q4_K_M.gguf": [
        2497281664,
        "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a"
    ],
    "weights/plus/mmproj-Qwen3VL-4B-Instruct-F16.gguf": [
        836180256,
        "256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331"
    ],
    "weights/vision/LICENSE": [
        7387,
        "b5c0e5cf74cf51af1ecbc4af597cfcd13fd9925611838884a681070838a14a50"
    ],
    "weights/vision/Notice": [
        299,
        "0a95eef747c669a519128cca815d39db1203f4fb0d52d62d3be3213378e0835e"
    ],
    "weights/vision/chat_template.json": [
        1050,
        "ad60d90252ed0b0705ba14e2d0ad0fec0beac1ea955642b54059b36052d8bc96"
    ],
    "weights/vision/config.json": [
        1373,
        "7ed3eed5be6924cc800e8a5e53fc405c1aab1aaf36bad65c33403b36c56827f5"
    ],
    "weights/vision/generation_config.json": [
        216,
        "533f191cc257b7de37a4fccd0a7a1706d75e1aa660f93efaa54e5a2a9f9aace9"
    ],
    "weights/vision/merges.txt": [
        1671839,
        "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"
    ],
    "weights/vision/model-00001-of-00002.safetensors": [
        3982649232,
        "41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8"
    ],
    "weights/vision/model-00002-of-00002.safetensors": [
        3526688744,
        "365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4"
    ],
    "weights/vision/model.safetensors.index.json": [
        65448,
        "c7dd78a4c6bea60b51332f1baf37b8f8124ecab2c35395a29a29825bf2619768"
    ],
    "weights/vision/preprocessor_config.json": [
        350,
        "f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0"
    ],
    "weights/vision/tokenizer.json": [
        7031645,
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    ],
    "weights/vision/tokenizer_config.json": [
        5702,
        "4abd3520120e266da84c0864fee064d1fb10806f02225911a47253dd38dc5f56"
    ],
    "weights/vision/vocab.json": [
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
    ]
}


class Hub(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urlsplit(newurl)
        if (u.scheme != "https" or u.username is not None or u.port not in (None, 443) or
                not (u.hostname == "modelscope.ai" or (u.hostname or "").endswith(".modelscope.ai"))):
            raise ValueError("Unexpected download host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def matches(path, length, expected):
    if path.stat().st_size != length:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest() == expected


def fetch(root, name, *, verify=False):
    length, digest = MANIFEST[name]
    final = root / name
    part = final.with_name(final.name + ".part")
    if final.resolve() != final or part.resolve() != part:
        raise ValueError("Refusing linked destination " + name)
    if final.exists():
        if not final.is_file() or not matches(final, length, digest):
            raise ValueError("Existing file differs. Inspect it before retrying " + name)
        return
    if verify:
        raise ValueError("Missing file " + name)
    final.parent.mkdir(parents=True, exist_ok=True)
    if part.exists() and (not part.is_file() or part.stat().st_nlink != 1 or part.stat().st_size > length):
        raise ValueError("Inspect the existing partial file for " + name)
    opener = build_opener(Hub())
    for attempt in range(5):
        start = part.stat().st_size if part.exists() else 0
        if start == length:
            break
        req = Request(URL + name, headers={"Accept-Encoding": "identity"})
        if start:
            req.add_header("Range", f"bytes={start}-")
        try:
            with opener.open(req, timeout=120) as response:
                if response.status == 200:
                    start = 0
                elif (response.status != 206 or
                      response.headers.get("Content-Range") != f"bytes {start}-{length-1}/{length}"):
                    raise ValueError("Unexpected range for " + name)
                with part.open("ab" if start else "wb") as dest:
                    while chunk := response.read(4 * 1024 * 1024):
                        if dest.tell() + len(chunk) > length:
                            raise ValueError("Response too large for " + name)
                        dest.write(chunk)
            if part.stat().st_size < length:
                raise OSError("Short transfer")
            break
        except (OSError, http.client.HTTPException):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    if not matches(part, length, digest):
        raise ValueError("Checksum mismatch. Move the partial file aside before retrying " + name)
    final.hardlink_to(part)
    part.unlink()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profiles", nargs="+", choices=[*PROFILES, "all"])
    cli.add_argument("--output", type=Path, default=Path("runtime/transfer"),
                     help="Cache directory containing weights/ (default runtime/transfer)")
    actions = cli.add_mutually_exclusive_group()
    actions.add_argument("--download", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    root = args.output.expanduser().resolve()
    folders = set(PROFILES.values()) if "all" in args.profiles else {PROFILES[p] for p in args.profiles}
    files = [k for k in sorted(MANIFEST) if k.split("/")[1] in folders]
    if not files or not all(re.fullmatch(r"weights/[a-zA-Z0-9.-]+/[a-zA-Z0-9_.-]+", k) for k in files):
        cli.error("Invalid file manifest")
    print(json.dumps(dict(files=len(files), bytes=sum(MANIFEST[k][0] for k in files),
                          folders=sorted(folders), output=str(root))))
    if not (args.verify or args.download):
        print("Preview only. Use --download to fetch or --verify to check offline.")
        return
    for name in files:
        try:
            fetch(root, name, verify=args.verify)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            cli.error(f"{name} {exc}")
        print("Verified", name, flush=True)


if __name__ == "__main__":
    main()
