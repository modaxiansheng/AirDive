"""Simulation-only number card policy. The caller owns reset and close.

Adapted from AirDive dojo_buttons, dojo_number, and dojo_card_review. Uses only
RGB-D, the instruction and robot feedback. No trial metadata enters the policy.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import re
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from airdive.control import Servo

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

def _read_card(rgb):
    pair = _rank(rgb)
    if pair is None:
        return None
    (digit, err), (_, other) = pair
    return digit if err <= .16 and other - err >= .007 else None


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


def _objects(obs):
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
        if .65 < w/h < 1.6 and area > .7*w*h:

            cards.append((np.median(points[:, :2], axis=0), pixels))
    return buttons, cards


def read_sequence(obs, events, *, review=True):
    """Associate two cards in button order, then confirm each value including zero."""
    text = " ".join(obs.instruction.lower().split()).strip(" .!")
    colours = re.findall(r"\b(red|blue|yellow|green) buttons?\b", text)
    if (not re.match(r"^(?:please )?(?:press|tap|click) ", text)
            or not re.search(r"\b(?:number|digit) cards?\b", text)
            or len(colours) != 2 or colours[0] == colours[1] or "confirm" not in text):
        return ()
    buttons, cards = _objects(obs)
    targets = sorted((b for b in buttons if b.colour == colours[0]), key=lambda b:b.box[0])
    confirm = [b for b in buttons if b.colour == colours[1]]
    if len(confirm) != 1 or len(targets) != 2 or len(cards) != 2:
        return ()
    chosen, crops = set(), []
    for button in targets:
        distances = [np.linalg.norm(p - button.xyz[:2]) for p, _ in cards]
        idx = int(np.argmin(distances))
        if idx in chosen or distances[idx] > .25:
            return ()
        chosen.add(idx)
        crops.append(cards[idx][1])
    if review:
        result = review_pair(*crops)
    else:
        raw = tuple(_read_card(image) for image in crops)
        result = Review(raw, raw if None not in raw else None, 'single-pass')
    events.append(dict(event='read', initial=result.initial, counts=result.counts, status=result.status))
    if result.counts is None:
        return ()
    sequence = []
    for button, count in zip(targets, result.counts):
        if count:
            sequence.append(replace(button, count=count))
        sequence.append(confirm[0])
    return tuple(sequence)


def execute(servo,obs,sequence,log):
    for i,button in enumerate(sequence):
        if servo.done:return
        xyz=np.asarray(button.xyz,dtype=float)
        if (xyz.shape!=(3,) or not np.isfinite([*xyz,obs.table_z]).all()
            or not .012<=xyz[2]-obs.table_z<=.155 or type(button.count)is not int
            or not 1<=button.count<=9):
            log.append(dict(event='rejected',press_reject='unsupported cap or count',index=i))
            return
        arm=choose_arm(obs,xyz)
        top=float(xyz[2])
        def seek(offset,phase,dwell,limit,eps):
            if servo.done:return
            z=max(obs.table_z+.005,top+offset)
            servo.move(arm,np.r_[xyz[:2],z],0.,0.,phase,dwell=dwell,limit=limit,tolerance=eps)
        def feedback():
            a=servo.env.proprio()[arm]
            return float(a.xyz[2]-top),float(np.linalg.norm(a.xyz[:2]-xyz[:2])),float(a.opening)
        seek(.067,'approach',5,36,.006)
        seek(.026,'prepare',3,12,.003)
        for j in range(button.count):
            if servo.done:return
            msg=dict(event="stroke",cap=i,arm=arm,stroke=j+1,requested=button.count,top_m=top,readings=[])
            log.append(msg)
            seek(.010,'hover',2,6,.002)
            if servo.done:return
            z,err,gap=feedback()
            if not np.isfinite([z,err,gap]).all() or err>.006 or gap>.09 or not .005<=z<=.016:
                msg['stop']='uncertain hover'
                seek(.067,'retract',2,14,.006)
                return
            # Move a few millimetres at a time. Stop the descent when measured
            # tracking is lost or contact forces start to separate the fingers.
            halted=False
            for dz in (.006,.002,-.002,-.006,-.009,-.009):
                seek(dz,'press',1,1,.002)
                if servo.done:return
                z,err,gap=feedback()
                if not np.isfinite([z,err,gap]).all():
                    msg['stop']='invalid hand feedback'
                    return
                msg['readings'].append([dz,z,err,gap])
                if err>.008 or gap>.20 or z<-.015:
                    halted=True
                    msg['stop']='lateral drift or spread'
                    break
                if gap>.045 or z-dz>.006:
                    msg['stop']='contact proxy'
                    halted=z>.009
                    break
            msg.setdefault('stop','bounded stroke')
            seek(.012,'clear cap',2,6,.003)
            seek(.026,'unpress',5,10,.0035)
            if servo.done:return
            z,err,gap=feedback()
            msg['returned']=[z,err,gap]
            if halted or not np.isfinite([z,err,gap]).all() or z<.018 or gap>.09 or err>.009:
                msg['aborted']=True
                seek(.067,'retract',2,14,.006)
                return
        seek(.067,'retract',2,14,.006)


def run_number(env, initial, output, *, review=True):
    """Run after a fresh reset, return the simulator's final verdict and measured times.

    The adapter's normal step and home routines send every joint command via
    _advance. This local wrapper logs pre-dispatch time and post-step encoders.
    It neither changes the command nor reads the simulator's private state.
    """
    if env.steps != 0 or env.max_steps < 1:
        raise ValueError("fresh episode required")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    names = ("number.json", "number-events.jsonl")
    if any((out / k).exists() for k in names):
        raise FileExistsError("existing number evidence")
    start = perf_counter()
    events, segments = [], []
    first_joint = first_motion = None
    stop = None
    rest = {a: np.array(v.xyz, copy=True) for a,v in initial.arms.items()}
    original = env._advance

    def stamp():
        return 1000. * (perf_counter() - start)

    def sample(dispatch):
        nonlocal first_motion
        arms = env.proprio()
        measured = stamp()
        xyz = {k: np.asarray(arms[k].xyz, dtype=float).tolist() for k in rest}
        opening = {k: float(arms[k].opening) for k in rest}
        delta = max(float(np.linalg.norm(rest[k] - xyz[k])) for k in rest)
        if not np.isfinite(delta) or not all(0 <= a <= 1 for a in opening.values()):
            raise RuntimeError("invalid joint feedback")
        if first_motion is None and env.steps > 0 and delta >= .001:
            first_motion = measured
        events.append(dict(event="feedback", step=env.steps, dispatch_ms=dispatch,
                           observed_ms=measured, xyz=xyz, opening=opening, displacement_m=delta))

    def advance(*args, **kwargs):
        nonlocal first_joint
        before = env.steps
        dispatch = stamp()
        if first_joint is None:
            first_joint = dispatch
        done = original(*args, **kwargs)
        if env.steps != before+1 or env.steps > env.max_steps:
            raise RuntimeError("unexpected simulator step count")
        sample(dispatch)
        return done

    sample(None)
    servo = Servo(env, start, segments)
    with patch.object(env, "_advance", advance):
        try:
            sequence = read_sequence(initial, events, review=review)
            if sequence:
                execute(servo, initial, sequence, events)
            else:
                stop = "unresolved cards or buttons"
        except (PlanningError, np.linalg.LinAlgError) as error:
            stop = str(error)
        if not servo.done and env.steps and env.steps < env.max_steps:
            env.home()
    native = env.result()
    if type(native["success"]) is not bool or len([r for r in events if r["event"]=="feedback"]) != env.steps+1:
        raise RuntimeError("incomplete simulator evidence")
    strokes = [r for r in events if r["event"]=="stroke"]
    if stop is None and not native["success"]:
        if strokes and (strokes[-1].get("aborted") or "returned" not in strokes[-1]):
            stop = strokes[-1].get("stop", "incomplete stroke")
        else:
            stop = "native failure"
    report = dict(native=native, success=native["success"], steps=env.steps, max_steps=env.max_steps,
                  first_joint_dispatch_ms=first_joint, first_motion_ms=first_motion, stop=stop,
                  elapsed_s=perf_counter()-start, calls=len(segments), strokes=len(strokes),
                  review=review, model_calls=0, readings=next((r for r in events if r["event"]=="read"),None))
    with (out / names[1]).open('x') as f:
        for event in events:
            print(json.dumps(event, allow_nan=False), file=f)
        for segment in segments:
            print(json.dumps(dict(event="segment", **segment), allow_nan=False), file=f)
    with (out / names[0]).open('x') as f:
        print(json.dumps(report, allow_nan=False), file=f)
    return report
