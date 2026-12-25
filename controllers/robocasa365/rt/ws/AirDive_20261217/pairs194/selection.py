"""Single, side-qualified drawer commands and calibrated RGB-D observations only."""
from dataclasses import dataclass
import re

import cv2
import numpy as np

from airdive.planner import PlanningError
from scripts import fixture_live
import camera_review

_REQUEST = re.compile(
    r"(?:(?:please|kindly) )?(?:fully )?(?:open|slide open|pull out) "
    r"(?:the |a )?(?:(left|right)(?:[- ]hand)? drawer|drawer on (?:the )?(left|right))[.!]?"
)


def side_for(text):
    """Match the entire imperative. Embedded nouns and compound instructions do not qualify."""
    if not isinstance(text, str):
        return None
    match = _REQUEST.fullmatch(" ".join(text.casefold().split()))
    if match is None:
        return None
    return 1 if (match[1] or match[2]) == "left" else -1


@dataclass(frozen=True)
class Choice:
    reason: str
    count: int = 0
    box: tuple = ()
    rail: object = None


def geometry(frame, base, basis, hand, side):
    """The nearest candidate is never a tie breaker, even with a high-confidence model box."""
    try:
        hand = np.asarray(hand, dtype=float)
        base = np.asarray(base, dtype=float)
        basis = np.asarray(basis, dtype=float)
        if side not in (-1, 1) or hand.shape != (3,) or base.shape != (3,) or basis.shape != (3, 3):
            return Choice("bad_proprioception")
        if not np.isfinite([base, hand]).all() or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-4):
            return Choice("bad_proprioception")
        if np.linalg.det(basis) < .99 or frame.K.shape != (3, 3) or frame.T.shape != (4, 4):
            return Choice("bad_calibration")
        if (not np.isfinite(frame.K).all() or not np.isfinite(frame.T).all() or
                min(frame.K[0, 0], frame.K[1, 1]) <= 0 or
                not np.allclose(frame.T[:3, :3].T @ frame.T[:3, :3], np.eye(3), atol=.001) or
                np.linalg.det(frame.T[:3, :3]) < .99 or
                not np.allclose(frame.T[3], [0., 0., 0., 1.])):
            return Choice("bad_calibration")
        if (frame.rgb.shape != (448, 448, 3) or frame.rgb.dtype != np.uint8 or
                frame.depth.shape != (448, 448) or not np.ptp(frame.rgb)):
            return Choice("bad_observation")
        if np.count_nonzero(np.isfinite(frame.depth) & (frame.depth > 0)) < .8 * frame.depth.size:
            return Choice("insufficient_depth")
        items = list(fixture_live.candidates(frame, base, basis, side))
        if not items:
            return Choice("no_rail")
        if len(items) != 1:
            return Choice("multiple_rails", len(items))
        rail, box = items[0]
        if min(box[0], box[1], 1000 - box[2], 1000 - box[3]) < 3:
            return Choice("clipped", 1)
        if any(side * ((p - base) @ basis)[1] > 0 for p in camera_review.border_evidence(frame, base, basis)):
            return Choice("edge_competitor", 1)
        if (not np.isfinite([rail.point, rail.inward]).all() or
                not np.isfinite([rail.yaw, rail.projection, rail.width]).all() or
                side * ((rail.point - base) @ basis)[1] <= 0 or rail.inward @ basis[:, 0] <= .88):
            return Choice("side_or_axis_conflict", 1)
        approach = rail.point - .12 * rail.inward + .26 * fixture_live.geom.UP
        if max(np.linalg.norm(rail.point-hand), np.linalg.norm(approach-hand)) > .95:
            return Choice("out_of_reach", 1)
        return Choice("unique_rail", 1, tuple(int(x) for x in box), rail)
    except (PlanningError, AttributeError, IndexError, ArithmeticError, ValueError, TypeError, cv2.error):
        return Choice("unsupported_geometry")


def observe_rail(frame, base, basis, hand, side, shifted=None):
    """One optional vertical recapture only when the original anchor contradicts hand height."""
    first = geometry(frame, base, basis, hand, side)
    audit = {"initial": first.reason, "initial_count": first.count, "recaptured": False}
    if first.reason != "no_rail" or shifted is None or base[2] <= hand[2] + .05:
        return first, audit
    try:
        proposed = camera_review.propose(frame, hand, base[2], has_handle=False, used_extra_view=False)
        if proposed is None:
            return first, audit
        z, support = proposed
        dz = float(z - base[2])
        if not np.isfinite(dz) or dz >= 0 or support < 1:
            return first, audit
        audit.update(recaptured=True, shift_m=dz)
        other = shifted(dz)
        moved = frame.T.copy()
        moved[2,3] += dz
        if (not np.allclose(other.K, frame.K, rtol=0, atol=1e-4) or
                not np.allclose(other.T, moved, rtol=0, atol=2e-4)):
            return Choice("shift_mismatch"), audit
        candidate = geometry(other, np.asarray(base) + [0., 0., dz], basis, hand, side)
        return candidate, audit
    except (PlanningError, AttributeError, IndexError, ArithmeticError, ValueError, TypeError, cv2.error):
        return Choice("invalid_recapture"), audit
