from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from airdive_fast import evaluate as fast
from airdive_v3 import bowls, evaluate as v3
from scripts import long_refine as refine, long_skills


@pytest.mark.parametrize("offsets", [
    [], [[0., 0., 0.]], [[0., 0., 0.], [.09, .01, 0.]],
    [[0., 0., 0.], [0., 0., .015]],
    [[0., 0., 0.], [.007, 0., 0.], [.014, 0., 0.]],
    [[0., 0., 0.], [np.nan, .001, 0.]],
])
def test_keep_missing_distinct_or_invalid_supports(monkeypatch, offsets):
    raw = {"stove": [np.asarray(v) for v in offsets]}
    monkeypatch.setattr(bowls, "locate", lambda _: raw)
    assert refine.locate(None) is raw


def test_concentric_rings_do_not_modify_unrelated_detections(monkeypatch):
    center = np.array([.128, -.191, .93])
    raw = {"stove": [center, center+[.001, -.002, 0.]], "bowl": [center+.14]}
    monkeypatch.setattr(bowls, "locate", lambda _: raw)
    result = refine.locate(None)
    assert len(raw["stove"]) == 2
    assert len(result["stove"]) == 1 and result["bowl"] is raw["bowl"]
    np.testing.assert_allclose(result["stove"][0], center+[.0005, -.001, 0.])


def test_refinement_is_local_and_restores_after_exit():
    before = v3.fingerprint, long_skills.bowls, bowls.locate, fast.propose
    expected = sha256(bytes.fromhex(long_skills.fingerprint()) + b"scripts/long_refine.py\0"
                      + Path(refine.__file__).read_bytes()).hexdigest()
    with pytest.raises(RuntimeError, match="stop"):
        with refine.refine_policy():
            assert fast.propose is long_skills.propose
            assert long_skills.bowls.locate is refine.locate
            assert bowls.locate is before[2]
            assert v3.fingerprint() == expected
            raise RuntimeError("stop")
    assert (v3.fingerprint, long_skills.bowls, bowls.locate, fast.propose) == before
