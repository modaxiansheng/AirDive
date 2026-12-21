"""Verify AirDive and reproduce published results or run new diagnostics on Linux.

python3 -IB quickstart.py [offline|physics|cpu] [--root DIR] [--mirror-first]
For a disconnected first run, place AirDive-policy.zip next to this script,
in the working directory or inside DIR. Offline scoring itself needs no network.
"""
import argparse
import hashlib
import http.client
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen
import zipfile

HERE = Path(__file__).resolve().parent
COMMIT = "1fd6babc7661ca0da70062eea1940bc1ed7bcd6b"
POLICY = "AirDive-policy.zip"
POLICY_SHA = "eb26abf77b050f547bee80326abc122cdc61199e890ab8572e02b464d10159d8"
# SHA-256 of sorted records (executable flag, SHA-256 of bytes, path).
# All 707 files and modes were compared with git ls-tree -r at COMMIT.
TREE_SHA = "ae21c04db40943d23cfd5992195c335b526809cb25906ca179ade054ac16e90f"
HUB = "https://www.modelscope.ai/models/songziying/AirDive/resolve/master/" + POLICY
GITHUB = "https://codeload.github.com/modaxiansheng/AirDive/zip/" + COMMIT
REMOTE = "https://github.com/modaxiansheng/AirDive.git"
CHUNK = 1024 * 1024
ERRORS = (OSError, ValueError, RuntimeError, http.client.HTTPException,
          zipfile.BadZipFile, subprocess.SubprocessError, EOFError)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verify(tree):
    require(tree.is_dir() and not tree.is_symlink(), f"Expected a local directory: {tree}")
    h = hashlib.sha256()
    size = count = 0
    for path in sorted(tree.rglob("*"), key=lambda p: p.relative_to(tree).as_posix()):
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        require(stat.S_ISREG(info.st_mode), f"Unexpected link or special file: {path}")
        size += info.st_size
        count += 1
        require(count <= 707 and size <= 219415001, f"Unexpected files or sizes under {tree}")
        mode = "x" if info.st_mode & 0o111 else "-"
        name = path.relative_to(tree).as_posix()
        h.update(f"{mode} {digest(path)} {name}\0".encode("utf-8"))
    require(h.hexdigest() == TREE_SHA,
            f"AirDive source contents or execution permissions differ from {COMMIT} in {tree}")


def unpack(archive, dest, policy):
    if policy:
        require(digest(archive) == POLICY_SHA, f"Wrong SHA-256 for {archive}")
    with zipfile.ZipFile(archive) as z:
        files = [i for i in z.infolist() if not i.is_dir()]
        require(len(files) == 707 and sum(i.file_size for i in files) == 219415001,
                "Archive does not match the AirDive release inventory")
        prefix = files[0].filename.split("/", 1)[0]
        require(prefix in ("AirDive", "AirDive-" + COMMIT), "Unexpected ZIP prefix")
        dest.mkdir()
        for item in files:
            parts = item.filename.split("/")
            mode = item.external_attr >> 16
            require(len(parts) > 1 and parts[0] == prefix and "\\" not in item.filename
                    and not {"", ".", ".."}.intersection(parts)
                    and stat.S_IFMT(mode) in (0, stat.S_IFREG), "Unsafe archive member")
            path = dest.joinpath(*parts[1:])
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as src, path.open("xb") as out:
                shutil.copyfileobj(src, out, CHUNK)
            path.chmod(0o755 if mode & 0o111 else 0o644)
    verify(dest)


def download(url, archive):
    req = Request(url, headers={"User-Agent": "AirDive-quickstart/1.0"})
    with urlopen(req, timeout=40) as src, archive.open("xb") as out:
        require(src.geturl().startswith("https://"), "Expected secure download")
        while data := src.read(CHUNK):
            require(out.tell() + len(data) <= 240 * CHUNK, "Unexpectedly large download")
            out.write(data)


def fetch_git(work, archive):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=work, env=env, timeout=600)
    git("init", "--bare", "--quiet", "source.git")
    work = work / "source.git"
    git("fetch", "--quiet", "--depth=1", "--no-tags", REMOTE, COMMIT)
    require(git("rev-parse", "FETCH_HEAD").decode().strip() == COMMIT, "Unexpected Git commit")
    git("archive", "--format=zip", "--prefix=AirDive/", "-o", str(archive), COMMIT)


def checkout(root, mirror_first=False):
    source = root / "AirDive"
    if os.path.lexists(source):
        try:
            verify(source)
        except ERRORS as exc:
            raise ValueError(f"{exc}. No files replaced. Use a fresh --root.") from exc
        return source
    local = next((p for p in (root / POLICY, Path.cwd() / POLICY, HERE / POLICY)
                  if p.is_file()), None)
    sources = [("GitHub codeload", GITHUB), ("ModelScope", HUB)]
    if mirror_first:
        sources.reverse()
    options = [(str(local), None)] if local else sources + [("GitHub git fetch", REMOTE)]
    for name, url in options:
        print(f"Loading AirDive from {name}", flush=True)
        with tempfile.TemporaryDirectory(prefix=".airdive-", dir=root) as temp:
            work = Path(temp)
            archive = local or (work / POLICY)
            staging = work / "AirDive"
            try:
                if url == REMOTE:
                    fetch_git(work, archive)
                elif url:
                    download(url, archive)
                unpack(archive, staging, url in (None, HUB))
            except ERRORS as exc:
                print(f"{name} failed: {exc}", file=sys.stderr)
                continue
            require(not os.path.lexists(source), f"Destination already exists: {source}")
            staging.rename(source)
            return source
    raise RuntimeError(f"Cannot verify release. Place the original {POLICY} in {root} and retry.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("offline", "physics", "cpu"), nargs="?", default="offline")
    parser.add_argument("--root", type=Path, default=Path.cwd() / "AirDive-run")
    parser.add_argument("--mirror-first", action="store_true",
                        help="Try ModelScope before GitHub for the source and simulator archives.")
    args = parser.parse_args()
    require(sys.version_info >= (3, 10), "Python 3.10 or later required")
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = checkout(root, args.mirror_first)
    print(f"Verified 707 files at {COMMIT} in {source}", flush=True)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "BASH_ENV")}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    subprocess.run(["bash", "reproduce.sh"], check=True, cwd=source, env=env)
    if args.mode != "offline":
        cache = root / "transfer"
        require(not cache.is_symlink(), f"Refusing linked cache: {cache}")
        cache.mkdir(exist_ok=True)
        env["AIRDIVE_MIRROR_FIRST"] = "1" if args.mirror_first else "0"
        helper = HERE / "region.py"
        cmd = ([sys.executable, "-IB", helper, args.mode, source, cache] if helper.is_file()
               else ["bash", "env/rebuild.sh", args.mode, cache])
        subprocess.run(cmd, check=True, cwd=source, env=env)


if __name__ == "__main__":
    try:
        main()
    except ERRORS as error:
        sys.exit(f"AirDive failed: {error}")
