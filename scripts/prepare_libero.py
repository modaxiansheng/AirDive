"""Provision pinned Base and PRO inputs in a new, portable Linux workspace."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import time
from urllib.request import urlopen
from urllib.error import HTTPError

REV = "eafdb809426b13153aa1e4c42d6601844217dfec"
DATA = "c86fc3b8293185a6f373677018ff3e37f8391602"
ARCHIVE = "aded841957793afc056f84e5c2a602be1199e404be7b2f46196096441dbd275f"
SRC = "https://codeload.github.com/Zxy-MLlab/LIBERO-PRO/tar.gz/" + REV
HUB = "https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/resolve/" + DATA
MANIFEST = Path(__file__).resolve().parents[1] / "resources" / "libero-pro.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tasks():
    table = json.loads(MANIFEST.read_text())
    require(len(table) == 320, "Expected 160 PRO tasks and 160 state files")
    for name, (size, digest) in table.items():
        require(re.fullmatch(r"(bddl_files|init_files)/libero_(10|goal|spatial|object)_"
                             r"(lan|task|swap|object)/[\w-]+\.(bddl|pruned_init)", name)
                and size > 0 and re.fullmatch("[a-f0-9]{40}", digest), "Invalid asset metadata")
    bddl = {(Path(n).parent.name, Path(n).stem) for n in table
            if n.startswith("bddl_files/") and n.endswith(".bddl")}
    states = {(Path(n).parent.name, Path(n).stem) for n in table
              if n.startswith("init_files/") and n.endswith(".pruned_init")}
    require(len(bddl) == 160 and states == bddl and
            all(sum(c == group for c, _ in bddl) == 10 for group, _ in bddl), "Mismatched PRO tasks")
    return table


def archive(root, download):
    target = root / "LIBERO-PRO.tar.gz"
    require(not target.is_symlink(), "Unexpected archive link")
    if not target.exists() and download:
        with tempfile.TemporaryDirectory(dir=root) as d:
            path = Path(d) / "source.tar.gz"
            with urlopen(SRC, timeout=180) as r, path.open("xb") as dest:
                shutil.copyfileobj(r, dest)
            target.hardlink_to(path)
    h = sha256()
    with target.open("rb") as source:
        for block in iter(lambda: source.read(2**20), b""):
            h.update(block)
    require(h.hexdigest() == ARCHIVE, "Upstream archive changed. Inspect before using.")
    return target


def original_files(path, checkout, install):
    """Compare against the pinned archive on every reuse. Never follow archive links."""
    prefix = "LIBERO-PRO-" + REV + "/"
    with tarfile.open(path, "r|gz") as tar:
        for item in tar:
            if item.isdir():
                continue
            rel = item.name.removeprefix(prefix)
            require(item.name.startswith(prefix) and item.isfile() and not Path(rel).is_absolute()
                    and ".." not in Path(rel).parts, "Unexpected source archive entry")
            if not (rel.startswith("libero/libero/") or rel in ("LICENSE", "README.md", "libero/__init__.py")):
                continue
            p = checkout / rel
            require(p.resolve() == p, "Unexpected checkout link")
            with tar.extractfile(item) as f:
                if p.exists():
                    require(p.is_file() and f.read() == p.read_bytes(), f"Modified original {rel}")
                elif install:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with p.open("xb") as dest:
                        shutil.copyfileobj(f, dest)
                else:
                    raise FileNotFoundError(p)


def extra(base, item, download):
    name, (size, digest) = item
    target = base / name
    require(target.resolve() == target, "Unexpected asset link")
    def matches(data):
        return len(data) == size and sha1(b"blob %d\0" % size + data,
                                         usedforsecurity=False).hexdigest() == digest
    if target.exists() or not download:
        require(matches(target.read_bytes()), "Asset differs " + name)
        return
    for attempt in range(5):
        try:
            with urlopen(f"{HUB}/{name}", timeout=40) as r:
                data = r.read(size + 1)
            require(matches(data), "Unexpected PRO bytes " + name)
            break
        except (OSError, HTTPError) as exc:
            if attempt == 4:
                raise
            time.sleep(min(int((getattr(exc, "headers", {}) or {}).get("Retry-After", 2**attempt)), 90))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as f:
        f.write(data)


def prepare(root, download, workers):
    root = root.expanduser().resolve()
    if download:
        root.mkdir(parents=True, exist_ok=True)
    source = root / "LIBERO-PRO"
    base = source / "libero/libero"
    original_files(archive(root, download), source, download)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda row: extra(base, row, download), tasks().items()))
    config = root / "config/config.yaml"
    datasets = root / "datasets"
    settings = {"benchmark_root": base, "assets": base / "assets", "bddl_files": base / "bddl_files",
                "init_states": base / "init_files", "datasets": datasets}
    require(config.resolve() == config and datasets.resolve() == datasets, "Unexpected config link")
    for key in ("benchmark_root", "assets", "bddl_files", "init_states"):
        require(settings[key].is_dir(), f"Missing {key}")
    text = json.dumps({key: str(path) for key, path in settings.items()}, indent=2) + "\n"
    if download:
        config.parent.mkdir(parents=True, exist_ok=True)
        datasets.mkdir(exist_ok=True)
        if not config.exists():
            with config.open("x") as f:
                f.write(text)
    require(config.read_text() == text, "Config mismatch. If you moved the cache, move config/config.yaml "
            "aside and run --download again to regenerate the local paths.")
    print(json.dumps(dict(PYTHONPATH=str(source), LIBERO_CONFIG_PATH=str(config.parent),
                          pro_files=320, benchmark_commit=REV, dataset_commit=DATA), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    m = parser.add_mutually_exclusive_group(required=True)
    m.add_argument("--download", action="store_true")
    m.add_argument("--check", action="store_true")
    args = parser.parse_args()
    prepare(args.root, args.download, args.workers)
