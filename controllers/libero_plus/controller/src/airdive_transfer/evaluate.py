"""Evaluate the alternative skill registry without changing the frozen v3 policy."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from airdive_v3 import evaluate
from scripts import native_eval
from . import bowls, compound, fixtures, groceries


def fingerprint():
    here = Path(__file__).resolve().parent
    digest = sha256(bytes.fromhex(native_eval.fingerprint()))
    for path in sorted(here.glob("*.py")):
        digest.update(b"airdive_transfer/" + path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


@contextmanager
def transfer_skills():
    skills = (groceries, bowls, fixtures, compound)
    registry = evaluate.SKILLS
    with native_eval.native_camera():
        try:
            evaluate.SKILLS = {skill.__name__.split(".")[-1]: skill for skill in skills}
            evaluate.fingerprint = fingerprint
            yield
        finally:
            evaluate.SKILLS = registry


if __name__ == "__main__":
    with transfer_skills():
        evaluate.main()
