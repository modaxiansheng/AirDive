"""Verify a local, frozen AirDive checkpoint using only the standard library."""
from __future__ import annotations

import argparse
from hashlib import sha1, sha256
import json
from pathlib import Path

CATALOG = json.loads(Path(__file__).with_name("models.json").read_text())
PROFILES = {"ranker": "ranker", "dojo": "ranker", "vision": "vision", "plus": "plus"}


def checksum(path, item):
    if "git_blob" in item:
        # Upstream identifies small metadata files by their Git object IDs.
        h = sha1(b"blob %d\0" % item["size"], usedforsecurity=False)
    else:
        h = sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def check(profile, weights, *, full=False):
    """Check a full checkpoint directory, or the single text-only Plus GGUF."""
    entry = CATALOG[PROFILES[profile]]
    gguf = profile == "plus"
    if gguf and not weights.is_file():
        raise ValueError("Expected the local Q4_K_M GGUF file")
    if not gguf and not weights.is_dir():
        raise ValueError("Expected a directory containing the frozen checkpoint")
    checked, skipped = [], []
    for item in entry["files"]:
        name = item["name"]
        path = weights if gguf else weights / name
        if not path.is_file():
            raise ValueError(f"Missing file: {name}")
        if path.stat().st_size != item["size"]:
            raise ValueError(f"Size mismatch: {name}")
        if name.endswith((".safetensors", ".gguf")) and not full:
            skipped.append(name)
            continue
        if checksum(path, item) != item.get("sha256", item.get("git_blob")):
            raise ValueError(f"Digest mismatch: {name}")
        checked.append(name)
    return dict(profile=profile, source=entry["source"], revision=entry["revision"],
                digests_verified=checked, size_only=skipped, full=not skipped)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", choices=PROFILES)
    parser.add_argument("--list", action="store_true", help="List pinned upstream model revisions")
    parser.add_argument("--weights", type=Path, help="Local checkpoint directory or Plus GGUF file")
    parser.add_argument("--full", action="store_true", help="Also read and hash every byte of the weights")
    args = parser.parse_args(argv)
    if args.list:
        if args.profile or args.weights is not None or args.full:
            parser.error("Use --list on its own")
        for name, key in PROFILES.items():
            entry = CATALOG[key]
            print(name, entry["source"], entry["revision"])
        return
    if not args.profile or args.weights is None:
        parser.error("Supply a profile and --weights, or use --list")
    try:
        report = check(args.profile, args.weights.expanduser(), full=args.full)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
