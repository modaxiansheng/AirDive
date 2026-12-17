"""Read printed counts and press raised coloured buttons from a single RGB-D view."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import re

import cv2
import numpy as np

from airdive.geometry import choose_arm, crop
from airdive.planner import Box, PlanningError


@dataclass(frozen=True)
class Button:
    box: Box
    xyz: tuple[float, float, float]  # centre of the unpressed top face
    colour: str
    count: int = 1


def _glyph(mask):
    x, y, w, h = cv2.boundingRect(mask)
    glyph = cv2.resize(mask[y:y+h, x:x+w].astype(np.float32),
                       (28, 40), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(glyph, (5, 5), 1.2), w / h


@lru_cache(maxsize=1)
def _alphabet():
    # Render a fixed alphabet, with no simulator images or fitted parameters.
    samples = []
    for digit in range(10):
        for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
                     cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX):
            for weight in (3, 6, 9):
                mask = np.zeros((96, 96), np.uint8)
                cv2.putText(mask, str(digit), (12, 78), font, 2.7, 1, weight)
                samples.append((digit, *_glyph(mask)))
    return tuple(samples)


def _read_card(rgb):
    """Match one dark, centred character on a light number card."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 3)
    h, w = gray.shape
    if min(h, w) < 14 or np.ptp(gray) < 40:
        return None
    inset = max(1, round(min(w, h) * .08))
    patch = gray[inset:-inset, inset:-inset]
    _, binary = cv2.threshold(patch, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if min(w, h) >= 30:
        # Remove isolated dark renderer speckles and their one-pixel bridges
        # to a printed stroke before computing the tight glyph bounds.
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    _, labels, stats, centres = cv2.connectedComponentsWithStats(binary)
    candidates = []
    for i, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if (height < h * .32 or area < h * w * .035 or width > w * .67
                or np.linalg.norm(centres[i] + inset - np.array([w, h])/2) > .2*max(h,w)):
            continue
        candidates.append(i)
    if len(candidates) != 1:
        return None
    observed, aspect = _glyph((labels == candidates[0]).astype(np.uint8))
    scores = np.full(10, np.inf)
    for digit, template, ratio in _alphabet():
        error = np.mean((observed - template)**2) + .08 * abs(aspect-ratio)
        scores[digit] = min(scores[digit], error)
    best, second = np.argsort(scores)[:2]
    if scores[best] > .16 or scores[second] - scores[best] < .007:
        return None
    return int(best)


def _colour(pixels):
    median = np.median(pixels, axis=0).astype(np.uint8)
    hue, saturation, value = cv2.cvtColor(median.reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0]
    if saturation < 90 or value < 60:
        return None
    if hue <= 13 or hue >= 170:
        return "red"
    if 98 <= hue <= 135:
        return "blue"
    if 39 <= hue <= 85:
        return "green"
    if 20 <= hue <= 35:
        return "yellow"
    return None


def _objects(obs, read_cards):
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    z = cloud[..., 2] - obs.table_z
    height, width = z.shape
    mask = valid & (z > .003) & (z < .15)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    buttons, cards = [], []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (min(w, h) < 8 or area < .45*w*h or not .45 <= w/h <= 2.2
                or x == 0 or y == 0 or x+w == width or y+h == height):
            continue
        region = np.s_[y:y+h, x:x+w]
        part = labels[region] == i
        points = cloud[region][part]
        top = float(np.quantile(points[:, 2], .9))
        cap = abs(points[:, 2] - top) <= .002
        pixels = obs.camera.rgb[region]
        if cap.mean() >= .32:
            colour = _colour(pixels[part][cap])
            centre, lengths, _ = cv2.minAreaRect(points[cap, :2].astype(np.float32))
            small, large = sorted(lengths)
            if colour and .018 < small <= large < .105 and large < 1.6 * small:
                box = tuple(round(float(a)*1000 / b) for a, b in zip(
                    (x, y, x+w, y+h), (width, height)*2))
                buttons.append(Button(box, (*centre, top), colour))
                continue
        if read_cards and .65 < w/h < 1.6 and area > .7*w*h:
            digit = _read_card(pixels)
            if digit is not None:
                cards.append((np.median(points[:, :2], axis=0), digit))
    return buttons, cards


def button_sequence(obs, history):
    """Ground only explicit press commands. Defer on ambiguous objects or count labels."""
    text = " ".join(obs.instruction.lower().split()).strip(" .!")
    colours = re.findall(r"\b(red|blue|yellow|green) buttons?\b", text)
    if history or not colours or not re.match(r"^(?:please )?(?:press|tap|click) ", text):
        return ()
    counted = bool(re.search(r"\b(?:number|digit) cards?\b", text))
    if counted:
        if len(colours) != 2 or colours[0] == colours[1] or "confirm" not in text:
            return ()
    elif not re.fullmatch(r"(?:please )?(?:press|tap|click) (?:the )?\w+ button(?: once)?", text):
        return ()
    try:
        buttons, cards = _objects(obs, counted)
    except (PlanningError, np.linalg.LinAlgError):
        return ()
    targets = sorted((b for b in buttons if b.colour == colours[0]), key=lambda b:b.box[0])
    if not counted:
        return tuple(targets) if len(targets) == 1 else ()
    confirm = [b for b in buttons if b.colour == colours[1]]
    if len(confirm) != 1 or len(targets) != len(cards) or not cards:
        return ()
    if re.search(r"\b(?:two|2)\b", text) and len(targets) != 2:
        return ()
    # One nearby card per button, in visual reading order. Duplicate assignments
    # indicate an occlusion or ambiguity, so do not guess a count.
    used, sequence = set(), []
    each = bool(re.search(r"\b(?:after each|confirm each)\b", text))
    for button in targets:
        distances = [np.linalg.norm(p - button.xyz[:2]) for p, _ in cards]
        nearest = int(np.argmin(distances))
        if nearest in used or distances[nearest] > .25:
            return ()
        used.add(nearest)
        count = cards[nearest][1]
        if count:
            sequence.append(replace(button, count=count))
        if each:
            sequence.append(confirm[0])
    if not each:
        sequence.append(confirm[0])
    return tuple(sequence)


def execute_buttons(servo, obs, sequence):
    """Close the jaws in free space. Lift clear between each physical stroke."""
    for button in sequence:
        if servo.done:
            return
        x, y, top = button.xyz
        arm = choose_arm(obs, np.asarray(button.xyz))
        high = top + .067
        servo.move(arm, np.array([x, y, high]), 0., 0., "approach", dwell=5, tolerance=.006)
        ready = np.array([x, y, top + .024])
        near = np.array([x, y, top + .006])
        down = np.array([x, y, max(obs.table_z+.005, top-.009)])
        servo.move(arm, ready, 0., 0., "prepare", dwell=2, tolerance=.003)
        for _ in range(button.count):
            if servo.done:
                return
            # Split the last centimetre from the descent to limit button rebound.
            servo.move(arm, near, 0., 0., "hover", dwell=2, limit=4, tolerance=.003)
            servo.move(arm, down, 0., 0., "press", dwell=5, limit=8, tolerance=.003)
            servo.move(arm, ready, 0., 0., "unpress", dwell=5, limit=9, tolerance=.004)
        servo.move(arm, np.array([x, y, high]), 0., 0., "retract", tolerance=.007)
