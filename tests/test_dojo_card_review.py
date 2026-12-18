"""Same-frame OCR checks using only OpenCV-rendered glyphs."""
import cv2
import numpy as np
import pytest

from scripts import dojo_card_review as reader


def card(digit):
    image = np.full((48, 48, 3), 225, np.uint8)
    cv2.putText(image, str(digit), (13, 36), cv2.FONT_HERSHEY_DUPLEX, 1.1, (25,) * 3, 2)
    return image


def noisy_eight():
    image = np.full((48, 48, 3), 225, np.uint8)
    cv2.putText(image, "8", (8, 39), cv2.FONT_HERSHEY_TRIPLEX, 1.4, (20,) * 3, 4)
    noise = np.random.default_rng(140).random(image.shape[:2])
    image[noise < .12] = 0
    image[noise > .88] = 255
    return image


@pytest.mark.parametrize("digit", range(10))
def test_preserve_clear_readings(digit, monkeypatch):
    monkeypatch.setattr(reader, "_recover", lambda crop: pytest.fail("unexpected retry"))
    a, b = card(digit), card(0)
    assert reader._rank(a)[0][0] == reader._read_card(a) == digit
    assert reader.review_pair(a, b) == reader.Review((digit, 0), (digit, 0), "unchanged")


def test_real_filters_keep_the_order_and_pixels():
    a, b = noisy_eight(), card(3)
    before = a.copy()
    assert reader.review_pair(a, b) == reader.Review((None, 3), (8, 3), "recovered")
    assert reader.review_pair(b, a) == reader.Review((3, None), (3, 8), "recovered")
    np.testing.assert_array_equal(a, before)


def test_reject_missing_evidence():
    blank = np.zeros_like(card(0))
    assert reader.review_pair(blank, card(2)) == reader.Review((None, 2), None, "abstained")
    assert reader.review_pair(noisy_eight(), blank).counts is None
    assert reader.review_pair(blank[:12], blank).counts is None


@pytest.mark.parametrize("bad", [None, np.zeros((48, 48), np.uint8), np.zeros((0, 4, 3), np.uint8),
                                 np.zeros((6, 7, 3), np.float32)])
def test_invalid_image(bad):
    with pytest.raises(ValueError):
        reader.review_pair(bad, card(4))


@pytest.mark.parametrize("last, expected", [
    (((4, .08), (2, .11)), 4),
    (((2, .08), (4, .11)), None),  # disagreement
    (((4, .10), (2, .12)), None),  # no improvement
    (((4, .08), (2, .081)), None),  # ambiguous
    (((9, .08), (4, .11)), None),  # outside the original pair
    (None, None),
])
def test_three_votes_required(monkeypatch, last, expected):
    weak = ((2, .10), (4, .102))
    vote = ((4, .08), (2, .11))
    scores = iter((weak, vote, vote, last))
    monkeypatch.setattr(reader, "_rank", lambda image: next(scores))
    assert reader._recover(card(4)) == expected
