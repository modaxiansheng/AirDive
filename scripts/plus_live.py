"""Shared single-camera policy settings."""
from hashlib import sha256
from pathlib import Path

from airdive_fast import evaluate as early
from airdive_v3 import evaluate
from scripts import plus_stratified, plus_visible
from scripts.plus_rules import ROOT, digest, write, v2_results


OUT = ROOT / "results/compare/plus56"


def fingerprint():
    h = sha256(bytes.fromhex(early.fingerprint()) + bytes.fromhex(plus_visible.config()["code"]))
    for name in ("plus_live.py", "plus_stratified.py"):
        h.update(name.encode()+b"\0"+(ROOT/"scripts"/name).read_bytes())
    return h.hexdigest()


def config():
    return dict(jobs=plus_stratified.jobs(), model=None, mesa=True, paced=True,
                code=fingerprint(), camera="perturbed_agentview_rgbd", transport="loopback",
                device="cpu")
