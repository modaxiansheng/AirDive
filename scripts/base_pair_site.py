"""Build the standalone LIBERO Base comparison from the released paired table."""
import argparse
import csv
import json
from pathlib import Path

if __package__:
    from . import base_pairs
else:
    import base_pairs

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PREFIX = "window.AIRDIVE_BASE_PAIRED = "


def encode(r):
    """Keep measured times at CSV precision. Derive the x-axis units in the browser."""
    ordinal = (SUITES.index(r["suite"]) * 10 + r["task"]) * 50 + r["episode"]
    flags = sum(r[v + "_success"] << k for k, v in enumerate(base_pairs.VERSIONS))
    motion = [r[v + "_motion_ms"] for v in base_pairs.VERSIONS]
    progress = [r[v + "_progress_ms"] for v in ("pose", "joint")]
    full = [r[v + "_full_s"] for v in base_pairs.VERSIONS]
    startup = [r[v + "_startup_s"] for v in base_pairs.VERSIONS]
    return [ordinal, flags, *motion, *progress, *full, *startup]


def render(source):
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        base_pairs.require(reader.fieldnames == base_pairs.FIELDS, "Unexpected paired table header")
        rows = base_pairs.check_table(reader)
    data = sorted(encode(r) for r in rows)
    base_pairs.require([r[0] for r in data] == list(range(2000)), "Missing or duplicate inputs")
    # Keep the surrounding static text in sync with a recorded run.
    totals = base_pairs.summarize(rows)
    scores = [v["successes"] for v in totals["versions"].values()]
    delta = totals["pairs"]["original_to_joint"]
    base_pairs.require(scores == [1843, 1844, 1905] and
                       (delta["gains"], delta["losses"], delta["tasks_up"]) == (65, 3, 3),
                       "Changed results require a review of the page copy")
    return PREFIX + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the committed data file")
    dest = ROOT / "docs" / "base-paired.js"
    content = render(ROOT / "results" / "base-paired.csv")
    if parser.parse_args().check:
        if dest.read_text(encoding="utf-8") != content:
            raise SystemExit("Run python -m scripts.base_pair_site to refresh the comparison.")
    else:
        dest.write_text(content, encoding="utf-8")
