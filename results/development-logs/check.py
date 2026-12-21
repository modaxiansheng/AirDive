"""Verify the public development snapshot against its index and checksums."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def fail_constant(value):
    raise ValueError(value)


def main():
    shards = [f"events-{i:02d}.jsonl" for i in range(10)]
    items = ["index.csv", *shards]
    expected = "".join(f"{hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}  {name}\n"
                       for name in sorted(items))
    require((ROOT / "SHA256SUMS").read_text(encoding="ascii") == expected, "Checksum mismatch")
    require(sorted(p.name for p in ROOT.glob("*.jsonl")) == shards, "Unexpected shard set")
    with (ROOT / "index.csv").open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 2293, "Index length")
    require(len({r["batch"] for r in rows}) == 81, "Batch count")
    require(len({r["job"] for r in rows}) == 1133, "Job count")
    require(Counter(r["kind"] for r in rows) == {
        "binary": 2200, "error": 10, "reward": 3, "candidate": 12,
        "comparison": 12, "displacement": 56}, "Record types")
    counts = Counter()
    seen = 0
    for number, name in enumerate(shards):
        lines = (ROOT / name).read_text(encoding="ascii").splitlines()
        require(len(lines) == min(250, len(rows) - number * 250), name)
        for line in lines:
            row = rows[seen]
            seen += 1
            entry = json.loads(line, parse_constant=fail_constant)
            label = f"record {seen}"
            require(entry["record"] == seen, label)
            for key in ("record", "batch", "job", "suite", "kind", "variant"):
                require(str(entry.get(key, "")) == row[key], f"{label} {key}")
            require(re.fullmatch(r"J\d{4}", row["job"]) and re.fullmatch(r"R\d{3}", row["batch"]), label)
            verdict = entry["result"].get("success")
            require((type(verdict) is bool) == (row["kind"] == "binary"), label)
            require(row["success"] == ("" if verdict is None else str(int(verdict))), label)
            require(row["steps"] == ("" if entry.get("steps") is None else str(entry["steps"])), label)
            for key in ("moves", "plans", "tick_commands"):
                n = len(entry.get(key, []))
                if key in row:
                    require(str(n) == row[key], f"{label} {key}")
                counts[key] += n
    require(seen == len(rows), "Missing records")
    require(counts == {"moves": 18064, "plans": 407, "tick_commands": 1403}, "Event counts")
    print(f"Verified {seen} development records across 81 batches and 1133 job definitions.")


if __name__ == "__main__":
    main()
