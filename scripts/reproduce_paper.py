"""Recompute the published empirical tables from recorded outcomes. No simulation or downloads."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/paper.sha256"
MANIFEST_SHA256 = "62187c2275868a84a21048da90e16a7cd6261bb1f543e062ea2530e890ce82c5"
STUDIES = (
    ("five_policies", "Five learned policies on LIBERO-Plus"),
    ("learned_policies", "Two learned policies and Geometry on LIBERO-PRO"),
    ("camera_schedules", "First-image schedules and the skill-decline control"),
    ("coverage", "Historical benchmark coverage"),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify():
    if MANIFEST.is_symlink() or digest(MANIFEST.read_bytes()) != MANIFEST_SHA256:
        raise ValueError("experiments/paper.sha256 differs from this version of the runner")
    files = set()
    for line in MANIFEST.read_text(encoding="ascii").splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9._/-]+)", line)
        if m is None:
            raise ValueError(f"invalid manifest entry {line!r}")
        expected, name = m.groups()
        path = ROOT / name
        if name in files or path.resolve() != path or not path.is_relative_to(ROOT):
            raise ValueError(f"repeated or indirect path {name}")
        if not path.is_file() or digest(path.read_bytes()) != expected:
            raise ValueError(f"missing or altered file {name}")
        files.add(name)
    return len(files)


def run(outdir):
    results = []
    for name, title in STUDIES:
        print(f"Computing {title} ...", file=sys.stderr, flush=True)
        cmd = [sys.executable, "-IBS", str(ROOT / "experiments" / name / "recount.py")]
        if outdir is not None:
            cmd.extend(["--tsv", str(outdir / (name + ".tsv"))])
        completed = subprocess.run(cmd, env=None, capture_output=True, text=True, encoding="utf8")
        if completed.returncode:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"{name} failed ({completed.returncode})\n{detail}")
        results.append(f"## {title}\n\n{completed.stdout.strip()}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="check input integrity and exit")
    mode.add_argument("--output", type=Path, metavar="NEW_DIR",
                      help="also write four TSV files, the terminal report and SHA256SUMS")
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        parser.error("use Python 3.10 or newer")
    dest = args.output
    if dest is not None and (dest.exists() or dest.is_symlink() or not dest.parent.is_dir()):
        parser.error("choose a new directory with an existing parent")
    count = verify()
    header = f"Verified {count} files for AirDive.\nInput manifest SHA-256 {MANIFEST_SHA256}"
    if args.verify_only:
        print(header)
        return
    intro = header + "\nOffline recount of archived outcomes. No new rollouts."
    if dest is None:
        print("\n\n".join([intro, *run(None)]))
        return
    # Stage the full release next to the requested directory. No partial reports on failure.
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".airdive-") as scratch:
        work = Path(scratch) / "result"
        work.mkdir()
        report = "\n\n".join([intro, *run(work)]) + "\n"
        (work / "report.txt").write_text(report, encoding="utf8", newline="\n")
        hashes = [f"{digest(p.read_bytes())}  {p.name}\n" for p in sorted(work.iterdir())]
        (work / "SHA256SUMS").write_text("".join(hashes), encoding="ascii", newline="\n")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        work.rename(dest)
        print(report, end="")
        print(f"\nSaved tables and report to {dest}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"Recount stopped. {exc}")
