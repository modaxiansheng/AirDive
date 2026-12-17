"""Deduplicate concentric RGB-D detections for the optional moka skill."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from airdive_v3 import bowls, evaluate as v3
from scripts import long_skills


def fingerprint():
    return sha256(bytes.fromhex(long_skills.fingerprint()) + b"scripts/long_refine.py\0"
                  + Path(__file__).read_bytes()).hexdigest()


def locate(obs):
    """Keep the uniqueness guard unless all burner centers coincide in 3D."""
    scene = bowls.locate(obs)
    centers = scene["stove"]
    if len(centers) < 2:
        return scene
    # Disconnected rings of one surface can both pass the 75 mm width
    # check. Require the entire cluster to fit in a 10 mm diagonal box,
    # preventing chained near-neighbors from merging distinct surfaces.
    xyz = np.asarray(centers)
    if np.isfinite(xyz).all() and np.linalg.norm(np.ptp(xyz, axis=0)) <= .010:
        return {**scene, "stove": [np.mean(xyz, axis=0)]}
    return scene


@contextmanager
def refine_policy():
    """Narrow the change to the moka source proposal and full dispatch."""
    with long_skills.long_policy():
        previous = long_skills.bowls, v3.fingerprint
        try:
            long_skills.bowls = SimpleNamespace(locate=locate)
            v3.fingerprint = fingerprint
            yield
        finally:
            long_skills.bowls, v3.fingerprint = previous


if __name__ == "__main__":
    with refine_policy():
        v3.main()
