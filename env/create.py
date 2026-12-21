"""Inspect or install one AirDive profile in a new Linux CPython 3.11 environment."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import venv

HERE = Path(__file__).resolve().parent
PROFILES = ("controller", "ranker", "vision", "dojo", "base-sim")
WHEEL = re.compile(
    r"[a-z0-9.-]+ @ https://(?:files\.pythonhosted\.org/packages|download-r2\.pytorch\.org/whl/cpu)/"
    r"[A-Za-z0-9.%_+/-]+\.whl --hash=sha256:[0-9a-f]{64}"
)


def inspect_lock(name):
    path = HERE / "locks" / (name + ".txt")
    lines = path.read_text(encoding="ascii").splitlines()
    packages = [s for s in lines if s and not s.startswith("#")]
    if not packages or not all(WHEEL.fullmatch(s) for s in packages):
        raise ValueError("Invalid lock entry in " + path.name)
    if len({s.split()[0] for s in packages}) != len(packages):
        raise ValueError("Repeated package in " + path.name)
    print(name, len(packages), "pinned wheels", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--create", type=Path, metavar="NEW_VENV",
                        help="Install the profile. Without this option, inspect the lock offline.")
    args = parser.parse_args()
    lock = inspect_lock(args.profile)
    if args.create is None:
        return
    if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 11)
            or sys.platform != "linux" or platform.machine() != "x86_64"):
        parser.error("Use Linux x86_64 with CPython 3.11")
    libc, version = platform.libc_ver()
    if libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 28):
        parser.error("The selected wheels need glibc 2.28 or newer")
    root = HERE.parent
    if not (root / "pyproject.toml").is_file() or not (root / "airdive").is_dir():
        parser.error("Place env/ at the root of the AirDive source checkout")
    dest = args.create.expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        parser.error("Choose a new environment directory")
    venv.EnvBuilder(with_pip=True).create(dest)
    python = str(dest / "bin" / "python")
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "PYTHON"))}
    clean.update(PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1",
                 HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    def run(*cmd):
        subprocess.run([python, "-I", *cmd], check=True, env=clean, cwd=root)
    run("-m", "pip", "install", "--no-cache-dir", "--no-index", "--only-binary=:all:",
        "--require-hashes", "--no-deps", "--force-reinstall", "-r", str(lock))
    run("-m", "pip", "install", "--no-index", "--no-deps", "--no-build-isolation",
        "--editable", str(root))
    run("-m", "pip", "check")
    run("-c", "import cv2, PIL, numpy, scipy, yaml, airdive")
    if args.profile in ("ranker", "dojo"):
        run("-c", "import torch; from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration")
    if args.profile == "dojo":
        run("-c", "import torchvision; from transformers import AutoProcessor")
    if args.profile == "vision":
        run("-c", "import torch, torchvision; from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration")
    if args.profile == "base-sim":
        run("-c", "import torch, mujoco, OpenGL, robosuite")
    print("Imports passed. Interpreter:", python)


if __name__ == "__main__":
    main()
