"""Evaluate short open-gripper approaches with AirDive's PRO skill registry."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from airdive_fast import evaluate as fast
from airdive_transfer import evaluate as transfer
from airdive_v3 import evaluate


def fingerprint():
    return sha256(bytes.fromhex(fast.fingerprint()) + bytes.fromhex(transfer.fingerprint())
                  + b"scripts/fast_pro.py\0" + Path(__file__).read_bytes()).hexdigest()


@contextmanager
def policy():
    with transfer.transfer_skills(), fast.fast_policy():
        evaluate.fingerprint = fingerprint
        yield


if __name__ == "__main__":
    with policy():
        evaluate.main()
