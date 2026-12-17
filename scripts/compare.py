"""Report matched latency from two runs including a same-trajectory comparison."""
from __future__ import annotations

import argparse
import json
from statistics import median

from airdive.report import distribution, read, stats


def signature(row):
    return (row["steps"], row["result"]["success"],
            [(p["text"], p.get("rejected")) for p in row["plans"]],
            [(m["arm"], m["phase"], m["steps"], m["xyz"], m["yaw"], m["opening"])
             for m in row["moves"]])


def detail(pairs, key):
    data = [(l[key], r[key]) for l, r in pairs if l[key] is not None and r[key] is not None]
    if not data:
        return dict(n=0)
    stream, serial = zip(*data)
    return dict(n=len(data), stream_median=median(stream), serial_median=median(serial),
                speedup=sum(serial)/sum(stream) if sum(stream) else None,
                faster_pairs=sum(s < b for s, b in data))


def overlap(row):
    """Intersect the first plan's wall time with the first approach in this trial."""
    if not row["moves"] or not row["plans"]:
        return None
    p, move = row["plans"][0], row["moves"][0]
    if "rejected" in p or move["phase"] != "approach" or move["at_step"] != p["at_step"]:
        return None
    decoded = p["start_ms"] + p["total_ms"]
    begin, end = move["start_ms"], move["end_ms"]
    return (max(0., decoded - begin),
            max(0., min(end, decoded) - max(begin, p["start_ms"])))


def overlap_summary(pairs):
    hits = [(overlap(x), overlap(y)) for x, y in pairs]
    valid = [(a, b) for a, b in hits if a is not None and b is not None]
    return {mode: dict(command_lead_ms=distribution(item[i][0] for item in valid),
                       approach_during_decoding_ms=distribution(item[i][1] for item in valid))
            for i, mode in enumerate(("stream", "serial"))}


def compare(stream, serial):
    a, left = read(stream)
    b, right = read(serial)
    if (a["mode"], b["mode"]) != ("stream", "serial") or any(
            a[k] != b[k] for k in ("weights","size","code","max_plans","device","jobs")):
        raise ValueError("need the same model, code, device, budget and ordered jobs")
    if a["device"] is None:
        raise ValueError("device identity not recorded")
    pairs = [(x, right[k]) for k,x in left.items() if all(
        "result" in r and "error" not in r for r in (x, right[k]))]
    models = {p["model"] for pair in pairs for row in pair for p in row["plans"]}
    if pairs and (len(models) != 1 or not all(models)):
        raise ValueError("unknown or inconsistent model")
    def metrics(subset):
        valid = [(x,y) for x,y in subset if all(r["plans"] and
                 not r["plans"][0].get("rejected") for r in (x,y))]
        return dict(n=len(subset),
                    first_command_ms=detail(subset,"first_move_ms"),
                    first_command_valid_initial_plan_ms=detail(valid,"first_move_ms"),
                    initial_overlap=overlap_summary(valid),
                    control_s=detail(subset,"seconds"),
                    episode_s=detail(subset,"end_to_end_s"))
    return dict(stream=stats(left.values()), serial=stats(right.values()),
                paired=metrics(pairs),
                same_actions=metrics([(l,r) for l,r in pairs if signature(l) == signature(r)]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stream")
    ap.add_argument("serial")
    args = ap.parse_args()
    print(json.dumps(compare(args.stream, args.serial), indent=2))
