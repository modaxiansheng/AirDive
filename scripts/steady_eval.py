"""Bound waypoint switching speed during repeated plate contact."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from airdive_v3 import evaluate
from scripts import long_refine


def fingerprint():
    return sha256(bytes.fromhex(long_refine.fingerprint()) + b"scripts/steady_eval.py\0"
                  + Path(__file__).read_bytes()).hexdigest()


class Contact(evaluate.Continuation):
    def move(self, arm, xyz, opening, yaw, phase, **kw):
        # The first target can be near the current wrist. For the following
        # increments, a single tolerance crossing must not end a push early.
        if (phase == "align plate" and self.log and self.log[-1]["phase"] == phase
                and self.log[-1]["arm"] == arm):
            kw["dwell"] = max(kw.get("dwell", 0), min(6, kw.get("limit", 36)))
        return super().move(arm, xyz, opening, yaw, phase, **kw)


@contextmanager
def steady_policy():
    with long_refine.refine_policy(), patch.multiple(evaluate, Continuation=Contact,
                                                     fingerprint=fingerprint):
        yield


if __name__ == "__main__":
    with steady_policy():
        evaluate.main()
