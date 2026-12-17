"""Verify the 8,000 LIBERO-PRO outcomes and generate the interactive task matrix."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json

from scripts.base_report import ROOT, SUITES, NAMES, check, parse, percentile
from scripts.base_schedule import CODE_SHA, schedule, signature

DIGESTS = {
    "lan": "39043d148d6a26ebb59e3a7ada228718a12f322abe712fa35e097def018b91a2",
    "object": "852bb9ca3c9c173cec204f3e2870119f949129681452358a16a7edbaecf395f4",
    "swap": "50516b4bc46ed0510545ec661342964c874f8b16a551cc91c2f05aa18bea7250",
    "task": "8ff826dc424f9d5bb96798545e38471aca5d9e8260b3c563b16ff3d8599c4449",
}
LABELS = ("Language", "Object", "Swap", "Task")


def read(axis):
    raw = (ROOT / "results" / f"pro-{axis}.csv").read_bytes().replace(b"\r\n", b"\n")
    check(sha256(raw).hexdigest() == DIGESTS[axis], f"Changed {axis} table")
    return [parse(r, axis=axis) for r in csv.DictReader(io.StringIO(raw.decode()))]


def verify():
    check(signature("overlap") == CODE_SHA["overlap"], "Changed public controller")
    manifests = schedule(pro=True)
    expected = {}
    for shard, batch in manifests.items():
        for i, line in enumerate(batch.splitlines()):
            job = json.loads(line)
            uid = sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
            check(uid not in expected, "Duplicate manifest ID")
            expected[uid] = (shard, i)
    rows = []
    for axis in DIGESTS:
        group = read(axis)
        keys = [(s + "_" + axis, t, e) for s in SUITES for t in range(10) for e in range(50)]
        check([(r["suite"], r["task"], r["episode"]) for r in group] == keys, "Roster mismatch")
        for r in group:
            check(r["id"] in expected, "Unknown or repeated job")
            shard, i = expected.pop(r["id"])
            r["cold"] = i == 0
            check((shard[0] == "pro800") == (8 <= r["episode"] <= 12), "Wrong stage")
            if r["first_segment_ms"] is None:
                check(r["steps"] == r["holds"], "Unaccounted commands")
        rows.extend(group)
    check(not expected and len({r["record_sha256"] for r in rows}) == 8000, "Incomplete evidence")
    return rows, manifests


def summary(rows):
    def count(key):
        return sum(r[key] for r in rows)
    times = [r["first_motion_ms"] for r in rows]
    return dict(n=len(rows), success=count("success"), no_motion=times.count(None),
                no_segment=sum(r["first_nonclearing_ms"] is None for r in rows),
                p95_ms=percentile(times, .95), ranked=count("model_selected"),
                early_wins=sum(r["success"] for r, t in zip(rows, times) if t is not None and t <= 100),
                wall_20s_wins=sum(r["success"] for r in rows if r["episode_s"] <= 20),
                episode_p95_s=percentile([r["episode_s"] for r in rows], .95))


def javascript(rows):
    # Each offset is an exact (axis, family, task, initial state) address.
    # Preserve threshold flags before rounding timings for display.
    def compact(r):
        t = r["first_motion_ms"]
        code = (r["success"] | r["model_selected"] << 1 |
                (r["first_nonclearing_ms"] is None) << 2 |
                (t is not None and t <= 100) << 3 | (r["episode_s"] <= 20) << 4)
        return [code, None if t is None else round(t, 6), round(r["episode_s"], 4)]

    body = dict(axes=LABELS, keys=list(DIGESTS), families=NAMES,
                rows=[compact(r) for r in rows])
    return "window.AIRDIVE_PRO = " + json.dumps(body, separators=(",", ":")) + ";\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="Regenerate docs/pro-run.js")
    args = cli.parse_args()
    rows, _ = verify()
    path = ROOT / "docs/pro-run.js"
    source = javascript(rows)
    if args.write:
        path.write_text(source, encoding="utf-8")
    check(path.read_text(encoding="utf-8") == source, "Stale PRO explorer")
    for key, part in [("all", rows), ("first", [r for r in rows if r["cold"]]),
                      ("later", [r for r in rows if not r["cold"]])]:
        print(key, json.dumps(summary(part)))
    for i, axis in enumerate(DIGESTS):
        print(axis, json.dumps(summary(rows[i*2000:(i+1)*2000])))
    groups = [summary(rows[i:i+50]) for i in range(0, 8000, 50)]
    print("All failed", sum(g["success"] == 0 for g in groups),
          "All succeeded", sum(g["success"] == 50 for g in groups))


if __name__ == "__main__":
    main()
