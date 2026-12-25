"""Immutable one-layout reserve batches for native RoboDojo exclusions."""
import hashlib
import json
from pathlib import Path

_DIGEST = "64a5d6eab147f637e42da2c689f224478d3a7312edd72eade06e885b82028a18"
# The upper bound is exclusive. All nine directories were checked for gaps.
_TASKS = {
    "imitate_sorting_sequence": (65, "Memory", 1600, 4),
    "make_kong": (65, "Long-Horizon", 600, 3),
    "play_tic_tac_toe": (75, "Long-Horizon", 1100, 3),
}


def _canonical(obj):
    # Match the base roster's JSONL record encoding, including its newline.
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _read(root):
    data = (Path(root) / "extras.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != _DIGEST:
        raise ValueError("Unexpected reserve roster")
    return data


def _initialize():
    data = _read(Path(__file__).resolve().parent)
    rows = json.loads(data)
    specs, groups, seen = {}, {}, set()
    for task, (end, dimension, steps, weight) in _TASKS.items():
        for seed in range(3):
            ids = groups[task, seed] = []
            for layout in range(50, end):
                idx = len(specs)
                batch = 1260 + idx
                job = dict(episode=layout, seed=seed, suite="robodojo", task=task)
                uid = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
                expect = dict(batch=batch, task=task, seed=seed, max_steps=steps,
                              dimension=dimension, weight=weight, jobs=[dict(job=job, uid=uid)])
                payload = _canonical(expect)
                if idx >= len(rows) or _canonical(rows[idx]) != payload or uid in seen:
                    raise ValueError(f"Invalid reserve layout in batch {batch}")
                seen.add(uid)
                specs[batch] = dict(expect, batch_sha256=hashlib.sha256(payload).hexdigest())
                ids.append(batch)
    if len(rows) != len(specs):
        raise ValueError("Extra reserve records")
    return specs, groups, data


SPECS, GROUPS, _DATA = _initialize()


def load_batch(root, batch):
    """Verify the caller's file and return a fresh, unshared batch specification."""
    if type(batch) is not int or not 1260 <= batch < 1425:
        raise ValueError("Unexpected reserve batch")
    data = _read(root)
    if data != _DATA:
        raise ValueError("Reserve roster mismatch")
    spec = json.loads(data)[batch - 1260]
    spec["batch_sha256"] = hashlib.sha256(_canonical(spec)).hexdigest()
    if spec["batch"] != batch or spec != SPECS[batch]:
        raise ValueError("Reserve batch mismatch")
    return spec
