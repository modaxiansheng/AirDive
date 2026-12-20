"""Count unequal pairs within anonymous reset groups. Uses only the standard library."""
from collections import defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

DIGEST = "64fbe184d530eab708f4065b0fc593d5265a03b32b26cae608c73979c6553ad4"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pair_counts(tokens, reference):
    """Compute all pair and reference-only mismatch counts for a group."""
    require(len(tokens) >= 2 and 0 <= reference < len(tokens), "Invalid reference")
    pairs = list(combinations(range(len(tokens)), 2))
    ref = [p for p in pairs if reference in p]
    def count(selected):
        return sum(tokens[i] != tokens[j] for i, j in selected)
    return [len(tokens), count(ref), len(ref), count(pairs), len(pairs)]


def audit():
    raw = Path(__file__).with_name("inputs.csv").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "Changed reset data")
    rows = list(csv.DictReader(raw.decode("ascii").splitlines()))
    groups = defaultdict(list)
    for r in rows:
        require(r["reference"] in ("0", "1"), "Invalid reference flag")
        require(re.fullmatch("[a-f0-9]{64}", r["rgb_token"]), "Invalid image token")
        require((r["height"], r["width"], r["channels"]) == ("480", "640", "3"), "Shape")
        groups[r["group"]].append(r)
    grippers = {tuple(r[k] for k in ("left_target","left_reading","right_target","right_reading"))
                for r in rows}
    require(len(grippers) == 1 and len(groups) == 5 and len(rows) == 14, "Record checks")
    counts = {}
    for entries in groups.values():
        name, = {r["input"] for r in entries}
        require(name not in counts, "Duplicate group")
        ref, = [i for i, r in enumerate(entries) if r["reference"] == "1"]
        counts[name] = pair_counts([r["rgb_token"] for r in entries], ref)
    totals = list(map(sum, zip(*counts.values())))
    require(totals == [14, 9, 9, 15, 15], "Total counts")
    counts["Total"] = totals
    return dict(columns=["records", "different_from_reference", "reference_comparisons",
                         "different_in_all_pairs", "all_pairs"],
                counts=counts, groups_differing=sum(v[3] > 0 for k,v in counts.items() if k != "Total"),
                identical_reported_gripper_values=len(grippers) == 1,
                exact_pairing_passed=totals[3] == 0)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
