"""Check a fixed RoboDojo audit snapshot using only local files."""
from collections import Counter
import csv
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without optimization")
root = Path(__file__).resolve().parent
files = {"capabilities.csv", "slots.csv", "supplement.csv", "timing.csv",
         "README.md", "summary.json", "check.py"}
entries = (root / "SHA256SUMS").read_text(encoding="ascii").splitlines()
assert len(entries) == len(files)
for line in entries:
    digest, filename = line.split("  ", 1)
    files.remove(filename)
    assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == digest
assert not files


def rows(name, fields):
    with (root / (name + ".csv")).open(encoding="ascii", newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == fields.split()
        records = list(reader)
        assert all(None not in r and None not in r.values() for r in records)
        return records


main = rows("slots", "slot capability original_status")
groups = rows("capabilities", "capability scheduled verified wins unresolved")
extra = rows("supplement", "slot capability original_group status success motion_ms formal_credit")
timing = rows("timing", "metric measured missing median p95 maximum")
obj = json.loads((root / "summary.json").read_text(encoding="ascii"))
for key in ("original_audit_utc", "supplement_snapshot_utc"):
    assert datetime.fromisoformat(obj[key]).utcoffset().total_seconds() == 0
assert obj["completed"] is False and obj["original_macro_success_percent"] is None
assert len(main) == 6300 and len(extra) == 118 and len(groups) == 5
assert [r["slot"] for r in main] == ["R%04d" % i for i in range(1, 6301)]
assert Counter(r["original_status"] for r in main) == {"covered": 6182, "unresolved": 118}
missing = {r["slot"]: r["capability"] for r in main if r["original_status"] == "unresolved"}
assert {r["slot"]: r["capability"] for r in extra} == missing
assert {r["capability"] for r in groups} == {"Generalization", "Long-Horizon", "Memory",
                                              "Open", "Precision"}
wins = 0
lo = hi = Fraction()
for r in groups:
    group = r["capability"]
    n, v, w, m = (int(r[k]) for k in ("scheduled", "verified", "wins", "unresolved"))
    assert 0 <= w <= v <= n and n > 0 and m == n - v
    assert n == sum(a["capability"] == group for a in main)
    assert m == sum(k == group for k in missing.values())
    lo += Fraction(20 * w, n)
    hi += Fraction(20 * (w + m), n)
    wins += w
assert wins == 3844 and [round(float(x), 6) for x in (lo, hi)] == obj["original_bounds_percent"]
assert len(timing) == 5
assert {r["metric"] for r in timing} == {"elapsed_s", "first_joint_dispatch_ms", "motion_ms",
                                          "nonhold_ms", "reset_s"}
for r in timing:
    n, m = int(r["measured"]), int(r["missing"])
    a, b, c = (float(r[key]) for key in ("median", "p95", "maximum"))
    assert n + m == 6182 and m >= 0 and 0 <= a <= b <= c and math.isfinite(c)
    if r["metric"] == "motion_ms":
        assert n == 6143 and m == 39 and round(b) == 17776
        assert obj["original_verified_motion_under_5s"] == 5682 <= n
        assert obj["original_wins_motion_under_5s"] == 3532 <= wins
assert Counter(r["original_group"] for r in extra) == {"blocked": 30, "other": 88}
counts = Counter()
for r in extra:
    assert r["formal_credit"] == "0"
    label = r["status"]
    if label == "verified":
        assert r["success"] in ("0", "1")
        counts["verified"] += 1
        counts["wins"] += int(r["success"])
        value = r["motion_ms"]
        assert not value or (math.isfinite(float(value)) and float(value) >= 0)
    else:
        assert r["success"] == r["motion_ms"] == ""
        assert label in {"reset_error", "reset_log_only", "feedback_error", "compute_error",
                         "unstable", "process_error", "unknown", "pending"}
        counts["pending" if label == "pending" else "unscored"] += 1
for key in ("verified", "wins", "pending", "unscored"):
    assert obj["supplement_" + key] == counts[key]
print("Original audit: 3844 wins / 6182 verified, 118 unresolved. No complete benchmark score.")
print("Separate supplement:", dict(counts), "Original credits: 0.")
