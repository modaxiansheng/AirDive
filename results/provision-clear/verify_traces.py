"""Validate the unmodified numerical streams for Provision/Clear with the public scoring kit."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
PHASES = ("calibration", "heldout")
MODELS = {"M": "SmolVLA", "P": "Pi0.5", "S": "OpenVLA-OFT-S", "X": "X-VLA"}
TOTALS = {
    "calibration": (2560, 967708, 43820, 95558),
    "heldout": (3200, 1209794, 55090, 119114),
}
FIELDS = "trace post initial_pos elapsed calls waits queue service replies queue_ns".split()


def require(ok, what):
    if not ok:
        raise ValueError(str(what))


def sha(content):
    return hashlib.sha256(content).hexdigest()


def close(x, y, field):
    require(abs(float(x) - float(y)) < 1e-8, field)


def bits(a, field):
    require(np.isin(a, [0, 1]).all(), field)
    return "".join(map(str, a.astype(int).tolist()))


def load_ledgers(root):
    result = {}
    for phase in PHASES:
        path = root / "paired-study" / "prospect" / "data" / (phase + ".csv.gz")
        with gzip.open(path, "rt", encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == TOTALS[phase][0], phase)
        for row in rows:
            key = row["eid"]
            require(key not in result and re.fullmatch(r"[MPSX]-\d{3}-(direct|look)", key), key)
            require(row["phase"] == phase and row["policy"] == MODELS[key[0]], key)
            require(row["trace_file"] == f"{key}.{row['attempt']}.npz", key)
            result[key] = row
    pairs = Counter()
    groups = Counter()
    for eid, row in result.items():
        require(row["branch"] in ("direct", "look"), eid)
        require(eid == row["pair_id"] + "-" + row["branch"], eid)
        pairs[(row["phase"], row["pair_id"])] += 1
        groups[(row["phase"], eid[0], row["branch"])] += 1
    require(len(pairs) == 2880 and set(pairs.values()) == {2}, "complete execution pairs")
    for phase in PHASES:
        for prefix in MODELS:
            for branch in ("direct", "look"):
                require(groups[(phase, prefix, branch)] == TOTALS[phase][0] // 8, (phase, prefix, branch))
    return result


def verify_record(raw, r):
    """Match raw commands, measured states, predicate bits, gripper, and request clocks."""
    n, m, c = int(r["steps"]), len(r["post_bits"]), int(r["calls"])
    k = int(r["step_cost"])
    shapes = dict(trace=(n, 18), post=(m, 16), initial_pos=(3,), elapsed=(n,))
    shapes.update({name: (c,) for name in FIELDS[4:]})
    with np.load(io.BytesIO(raw), allow_pickle=False) as src:
        require(len(src.files) == len(FIELDS) and set(src.files) == set(FIELDS), "numeric fields")
        data = {name: src[name] for name in FIELDS}
    for name, val in data.items():
        kind = {"calls": "<i4", "queue_ns": "<i8"}.get(name, "<f8")
        require(val.shape == shapes[name] and val.dtype.str == kind and np.isfinite(val).all(), name)
    trace, post, times = (data[f] for f in ("trace", "post", "elapsed"))
    require(sha(trace[:, :8].tobytes()) == r["commands"], "action digest")
    require(np.isin(trace[:, 7], [0, 1]).all(), "mode")
    require(bits(trace[:, 17], "task signal") == r["command_bits"], "command_bits")
    require(bits(post[:, 12], "returned done") == r["post_bits"], "post_bits")
    require(bits(post[:, 13], "immediate predicate") == r["post_checks"], "post_checks")
    hits = np.flatnonzero(trace[:, 17])
    require((int(hits[0]) + 1 if len(hits) else 0) == int(r["success_step"]), "native hit")
    require(m == (70 if len(hits) else 0) and (not len(hits) or hits[0] == n-1), "diagnostic length")
    if m:
        require(np.array_equal(post[:, 15], np.abs(post[:, 10] - post[:, 11])), "gap in metres")
        require((np.diff(post[:, 14]) > 0).all(), "diagnostic timing")
        require((post[:, [0, 1, 3, 4, 5]] == 0).all(), "withdrawal actions")
        require((post[:20, 6] == trace[-1, 6]).all() and (post[20:, 6] == -1).all(), "gripper actions")
        require(np.array_equal(post[:, 2], np.repeat([0., .1, 0.], [30, 20, 20])), "vertical actions")
        close(r["grip_hit_m"], abs(trace[-1, 15] - trace[-1, 16]), "grip at hit")
        close(r["grip_after_hold_m"], post[19, 15], "grip after hold")
        close(r["grip_final_m"], post[-1, 15], "final grip")
        close(r["retreat_z_m"], post[-1, 9] - post[19, 9], "retraction")
    for end, field in ((300, "native"), (450, "native450")):
        hit = int(len(hits) > 0 and n <= end)
        require(hit == int(r[field]), field)
        require(hit * int(post[20:, 13].all()) == int(r[f"release_all50_{end}"]), "withdrawal outcome")
    require(times[0] > 0 and (np.diff(times) > 0).all(), "monotone clock")
    for index, field in ((0, "first_step_s"), (k, "first_policy_step_s"),
                         (min(300, n)-1, "wall300_s"), (-1, "wall450_s")):
        close(times[index], r[field], field)
    origin = data["initial_pos"]
    for start, point, label in ((0, origin, "first_move"), (k, trace[k-1, 8:11] if k else origin,
                                                          "first_policy_move")):
        moved = np.flatnonzero(np.linalg.norm(trace[start:, 8:11] - point, axis=1) >= .001)
        require(len(moved) > 0, label)
        i = start + int(moved[0])
        require(i+1 == int(r[label+"_step"]), label+"_step")
        close(times[i], r[label+"_s"], label+"_s")
    calls = data["calls"]
    early = calls < 300
    require(c > 0 and calls[0] == k and calls[-1] < n and (np.diff(calls) > 0).all(), "calls")
    require(early.sum() == int(r["calls300"]), "calls300")
    require(np.allclose(data["queue_ns"] * 1e-9, data["queue"], atol=1e-12, rtol=0), "queue units")
    require((data["queue"] <= data["waits"] + 1e-5).all(), "queue duration")
    for name, full, prefix in (("waits", "wait_s", "wait300_s"), ("service", "service_s", "service300_s"),
                               ("queue", "queue450_s", "queue300_s")):
        require((data[name] >= 0).all(), name)
        close(data[name].sum(), r[full], full)
        close(data[name][early].sum(), r[prefix], prefix)
    require((np.diff(data["replies"]) > 0).all(), "reply order")
    close(r["first_policy_service_return_s"], data["replies"][0], "first response")
    return (1, n, m, c)


def run(root, folder, choose=None):
    reference = load_ledgers(root)
    with (HERE / "traces.csv").open(encoding="utf8", newline="") as f:
        index = list(csv.DictReader(f))
    require(len(index) == len(reference) and {r["eid"] for r in index} == set(reference), "complete manifest")
    with (HERE / "parts.csv").open(encoding="utf8", newline="") as f:
        listing = list(csv.DictReader(f))
    parts = {r["part"]: r for r in listing}
    require(len(listing) == len(parts) == 8, "eight unique parts")
    blocks = defaultdict(dict)
    part_totals = defaultdict(Counter)
    for rec in index:
        eid, archive = rec["eid"], rec["archive"]
        r = reference[eid]
        require(rec["phase"] == r["phase"] and rec["original_sha256"] == r["trace_sha256"], eid)
        require(rec["trace_file"] == r["trace_file"] and rec["policy"] == r["policy"], "filename")
        require(archive == f"AirDive-PC-20261229-{r['phase']}-{eid[0]}.zip" and archive in parts, archive)
        require(parts[archive]["phase"] == r["phase"] and parts[archive]["policy"] == r["policy"], eid)
        require((rec["pair"], rec["branch"]) == (r["pair_id"], r["branch"]), eid)
        require(rec["steps"] == r["steps"] and rec["calls"] == r["calls"], eid)
        require(int(rec["post_steps"]) == len(r["post_bits"]), eid)
        require(rec["trace_file"] not in blocks[archive], eid)
        blocks[archive][rec["trace_file"]] = rec
        part_totals[archive].update(branches=1, task_steps=int(r["steps"]),
                                    follow_up=len(r["post_bits"]), requests=int(r["calls"]))
    require(set(parts) == set(blocks), "all archive names")
    for archive, totals in part_totals.items():
        require(all(int(parts[archive][k]) == v for k, v in totals.items()), archive)
    counts = Counter()
    grand = {phase: [0, 0, 0, 0] for phase in PHASES}
    if choose:
        require(set(choose) <= set(blocks), "unknown part")
    for fn, members in sorted(blocks.items()):
        if choose and fn not in choose:
            continue
        src = folder / fn
        require(src.stat().st_size == int(parts[fn]["bytes"]) < 100_000_000, f"{fn} byte count")
        require(sha(src.read_bytes()) == parts[fn]["sha256"], f"{fn} sha256")
        with zipfile.ZipFile(src) as z:
            require(len(z.infolist()) == len(members) and set(z.namelist()) == set(members), fn)
            for name, rec in members.items():
                require(z.getinfo(name).file_size == int(rec["numeric_bytes"]) < 1_000_000, name)
                content = z.read(name)
                require(sha(content) == rec["numeric_sha256"], name)
                try:
                    sizes = verify_record(content, reference[rec["eid"]])
                except Exception as e:
                    raise ValueError(f"{fn} {name}: {e}") from e
                phase = rec["phase"]
                grand[phase] = [a+b for a, b in zip(grand[phase], sizes)]
                counts[rec["eid"]] += 1
        print("OK", fn, len(members), flush=True)
    if not choose:
        require(set(counts) == set(reference) and set(counts.values()) == {1}, "all branches once")
        for phase in PHASES:
            require(tuple(grand[phase]) == TOTALS[phase], phase)
    print("PARTIAL" if choose else "ALL", "branches, task steps, follow-up steps, requests")
    print(json.dumps(grand, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path, help="Extracted AirDive-Reproduction directory")
    parser.add_argument("--folder", type=Path, default=HERE, help="Directory of numerical ZIP files")
    parser.add_argument("--part", action="append", help="Validate a named ZIP only. Repeat to select several.")
    args = parser.parse_args()
    run(args.kit, args.folder, args.part)
