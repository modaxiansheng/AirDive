"""Ground tableware and drawer language in the perturbed agent-view RGB-D frame."""
from contextlib import contextmanager
from dataclasses import replace
from itertools import product
import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from airdive_transfer import fixtures as hardware
from airdive_v3 import bowls, compound, evaluate, fixtures
from scripts import plus_visible as visible


def normalize(text):
    """Normalize noun phrases before routing, keeping spatial relations and order."""
    text = visible.normalize(" ".join(re.findall("[a-z]+", text.lower())))
    for pattern, word in (
            (r"(?:round|rounded|circular|curved) (?:container|dish|vessel)", "bowl"),
            (r"(?:dark ?hued|dark ?colored|dark|black) (?:dish|vessel|container)", "black bowl"),
            (r"(?:upper|top) (?:storage )?(?:compartment|drawer)", "top drawer"),
            (r"(?:lower|bottom) (?:storage )?(?:compartment|drawer)", "bottom drawer"),
            (r"middle (?:storage )?compartment", "middle drawer"),
            (r"storage unit|cupboard", "cabinet"),
            (r"cooking appliance|cooktop|stovetop", "stove"),
            (r"cups?", "mug"), (r"dish|saucer", "plate"),
            (r"activate", "turn on"), (r"deactivate", "turn off"),
            (r"closed|shut", "close")):
        text = re.sub(r"\b(?:"+pattern+r")\b", word, text)
    return text


def _edge(points, height, low, high):
    """Fit a partial circular contour and reject short or inconsistent arcs."""
    rim = points[points[:, 2] > height-.002, :2]
    if len(rim) < 16 or np.ptp(rim, axis=0).max() < .08:
        return None
    xy, radius = bowls._circle(rim)
    if not low < radius < high or np.linalg.norm(xy) > .6:
        return None
    if np.median(abs(np.linalg.norm(rim-xy, axis=1)-radius)) < .0035:
        return xy, radius


def _plates(parts):
    """Recover centers and diameters when the image clips a low plate."""
    for item in parts:
        if .010 < item.h < .045:
            fit = _edge(item.points, item.h, .05, .086)
            if fit is not None:
                center, radius = fit
                item = replace(item, xy=center, size=np.full(2, 2*radius))
        yield item


def combined(obs, servo, text):
    text = normalize(text)
    if "mug" not in text or "left plate" not in text or "right plate" not in text:
        return visible.combined(obs, servo, text)
    parts = compound._parts

    def profile(frame, lower, upper):
        return _plates(parts(frame, lower, upper))

    with patch.object(compound, "_parts", profile):
        return compound._cups(obs, servo, text)


def _raised(obs, source):
    """Disambiguate visually similar bowls by the elevation of their support."""
    if "top drawer" in source:
        lower, upper = .205, .22
    elif "stove" in source:
        lower, upper = .068, .095
    else:
        return None
    rims = []
    for part in compound._parts(obs, lower, upper):
        fit = _edge(part.points, part.h, .047, .061)
        if fit is not None:
            rims.append(np.r_[fit[0], part.h+obs.table_z])
    return rims[0] if len(rims) == 1 else None


def _by_ramekin(obs, scene, source):
    """Use low horizontal rims when the reference or a candidate is recolored."""
    enhanced = {k: list(v) for k, v in scene.items()}
    for part in compound._parts(obs, .036, .055):
        fit = _edge(part.points, part.h, .037, .06)
        if fit is None:
            continue
        xy, radius = fit
        kind = "ramekin" if radius < .047 else "bowl"
        if all(np.linalg.norm(xy-p[:2]) > radius for p in enhanced[kind]):
            enhanced[kind].append(np.r_[xy, part.h+obs.table_z])
    if len(enhanced["ramekin"]) == 1 and len(enhanced["bowl"]) > 1:
        return bowls._select(enhanced, source, obs.table_z)


def place_bowl(obs, servo, text):
    text = normalize(text)
    parsed = bowls._parse(text)
    if not parsed or parsed[1] != "plate":
        return visible.place_bowl(obs, servo, text)
    relation = parsed[0]
    if "next to" in relation and "ramekin" in relation:
        scene = bowls.locate(obs)
        if scene["ramekin"] and len(scene["bowl"]) >= 2:
            return visible.place_bowl(obs, servo, text)
        source = _by_ramekin(obs, scene, relation)
    else:
        source = _raised(obs, relation)
        if source is None:
            return visible.place_bowl(obs, servo, text)
        scene = bowls.locate(obs)
    if not scene["plate"]:
        parts = _plates(compound._parts(obs, .003, .022))
        plates = [np.r_[p.xy, p.h+obs.table_z] for p in parts
                  if .105 < p.size[0] <= p.size[1] < .16 and p.h > .01]
        if len(plates) == 1:
            scene["plate"] = plates
    if source is None or not scene["plate"]:
        return visible.place_bowl(obs, servo, text)
    far = source[0]-obs.arms["right"].xyz[0] > .30
    if "drawer" in relation or far:
        bowls.transfer(servo, source, scene["plate"][0], side=1, yaw=np.pi/2)
    else:
        bowls.transfer(servo, source, scene["plate"][0])
    return True


def _handles(obs):
    bars = fixtures.handles(obs)
    if len(bars) == 3:
        return bars
    xyz, rgb = fixtures._scene(obs)
    cabinet = hardware._cabinet(xyz)
    if cabinet is not None:
        return [bar+[0., 0., obs.table_z] for bar in cabinet[2]]
    z = xyz[..., 2]
    bright = rgb.mean(axis=0)
    white = np.quantile(bright, .95)
    metal = (np.ptp(rgb, axis=0) < 12) & (bright > .25*white) & (bright < .8*white)
    layers = []
    for height in (.05, .118, .19):
        options = [center for _, center, (dx, dy, dz) in
                   fixtures._parts(xyz, metal & (abs(z-height) < .012))
                   if .06 < dx < .11 and .006 < dy < .045 and .005 < dz < .026]
        if not options:
            return bars
        layers.append(options)
    aligned = [group for group in product(*layers) if np.ptp(group, axis=0)[0] < .012]
    if len(aligned) == 1:
        return [bar+[0., 0., obs.table_z] for bar in aligned[0]]
    return bars


def fixture(obs, servo, text):
    text = normalize(text)
    if "drawer" in text and ("open" in text or "close" in text):
        bars = _handles(obs)
        with patch.object(fixtures, "handles", return_value=bars):
            if "bottom" in text and "bowl" in text:
                transfer = bowls.transfer

                def reach(arm, source, destination, *, side):
                    # Pinch the near edge to shorten the reach. Leave space
                    # between the far rim and the closed drawer directly above.
                    goal = destination + [0., .014*side, 0.]
                    transfer(arm, source, goal, side=1, yaw=np.pi/2)

                with patch.object(bowls, "transfer", reach):
                    return hardware.handle(obs, servo, text)
            return hardware.handle(obs, servo, text)
    if "bottle" in text and "rack" in text:
        detect = fixtures._bottle

        def neck(xyz, rgb):
            found = detect(xyz, rgb)
            return found if found is not None else hardware._neck(xyz)

        with patch.object(fixtures, "_bottle", neck):
            return hardware.handle(obs, servo, text)
    return hardware.handle(obs, servo, text)


@contextmanager
def skills():
    changes = {"bowls": place_bowl, "fixtures": fixture, "compound": combined}
    with visible.skills(), patch.dict(evaluate.SKILLS, {
            key: SimpleNamespace(handle=handler) for key, handler in changes.items()}):
        yield
