"""Optional same-frame review of two already localized number cards."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from scripts.dojo_buttons import _alphabet, _glyph, _read_card


@dataclass(frozen=True)
class Review:
    initial: tuple[int | None, int | None]
    counts: tuple[int, int] | None
    status: str


def _rank(rgb):
    """Expose the two lowest template errors using the button reader's crop rules."""
    gray = cv2.medianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 3)
    h, w = gray.shape
    if min(w, h) < 14 or np.ptp(gray) < 40:
        return None
    inset = max(1, round(min(w, h) * .08))
    _, binary = cv2.threshold(gray[inset:-inset, inset:-inset], 0, 1,
                              cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if min(w, h) >= 30:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    _, labels, stats, centres = cv2.connectedComponentsWithStats(binary)
    candidates = [
        i for i, (_, _, width, height, area) in enumerate(stats[1:], 1)
        if height >= h * .32 and area >= h * w * .035 and width <= w * .67
        and np.linalg.norm(centres[i] + inset - np.array([w, h]) / 2) <= .2 * max(h, w)
    ]
    if len(candidates) != 1:
        return None
    glyph, aspect = _glyph((labels == candidates[0]).astype(np.uint8))
    errors = np.full(10, np.inf)
    for digit, template, ratio in _alphabet():
        error = np.mean((glyph - template)**2) + .08 * abs(aspect - ratio)
        errors[digit] = min(errors[digit], error)
    return tuple((int(i), float(errors[i])) for i in np.argsort(errors)[:2])


def _recover(rgb):
    original = _rank(rgb)
    if original is None:
        return None
    (best, error), (second, other) = original
    if error > .16 or other - error >= .007:
        return None
    votes = set()
    for image in (cv2.GaussianBlur(rgb, (5, 5), 1.0),
                  cv2.GaussianBlur(rgb, (5, 5), 1.4), cv2.blur(rgb, (5, 5))):
        ranked = _rank(image)
        if ranked is None:
            return None
        (digit, score), (_, runner_up) = ranked
        if digit not in (best, second) or score >= error or runner_up - score < .007:
            return None
        votes.add(digit)
    return votes.pop() if len(votes) == 1 else None


def review_pair(left: np.ndarray, right: np.ndarray) -> Review:
    """Read two uint8 RGB crops in button order. Abstain on unresolved ambiguity."""
    for image in (left, right):
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                image.ndim != 3 or image.shape[2] != 3 or image.size == 0):
            raise ValueError("Expected nonempty uint8 RGB crops")
    initial = _read_card(left), _read_card(right)
    if None not in initial:
        return Review(initial, initial, "unchanged")
    if initial == (None, None):
        return Review(initial, None, "abstained")
    index = initial.index(None)
    digit = _recover((left, right)[index])
    if digit is None:
        return Review(initial, None, "abstained")
    counts = (initial[0], digit) if index else (digit, initial[1])
    return Review(initial, counts, "recovered")
