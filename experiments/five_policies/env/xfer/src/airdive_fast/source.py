"""Predict only the first elevated endpoint from the current agent-view image.

Placement, insertion and grasping remain with the full visual skill. This
module has no access to episode IDs, previous rollouts or simulator state.
"""
from dataclasses import dataclass
import re

import numpy as np

from airdive_v3 import bowls, compound, fixtures
from airdive_v3.evaluate import Hover, Preview


@dataclass(frozen=True)
class Approach:
    xyz: np.ndarray
    yaw: float
    pitch: float = 0.

    def eligible(self, table, hand):
        return (self.xyz.shape == (3,) and np.isfinite([*self.xyz, self.yaw, self.pitch, table]).all()
                and min(hand[2], self.xyz[2]) >= table + .125
                and .008 < np.linalg.norm(self.xyz - hand) <= .95)


def _cup(obs, text):
    # A low packet is picked before a tall cup unless ordered otherwise.
    if "pudding" in text and "then" not in text.partition("pudding")[0]:
        packets = [p for p in compound._parts(obs, .018, .052)
                   if .032 < p.size[0] < .068 and .058 < p.size[1] < .115 and p.h < .05]
        if packets:
            packet = max(packets, key=lambda p: len(p.points))
            return Approach(np.r_[packet.xy, obs.table_z + .208], packet.yaw)
        return None
    rims = compound._rims(obs)
    if not rims:
        return None
    yellow = "yellow" in text
    if "microwave" in text:
        mug = max(rims, key=compound._yellow)
        handle = mug.points[:, 1].min()
        if not yellow or mug.xy[1] - handle < mug.size[1]/2 + .012:
            return None
        return Approach(np.array([mug.xy[0], handle-.05, obs.table_z+.169]), np.pi/2, 1.25)
    if "left plate" in text and "right plate" in text:
        if len(rims) < 2:
            return None
        yellow = (text.index("left plate") < text.index("right plate")) == (
            "yellow" in text.partition("mug")[0])
    mug = (max(rims, key=compound._yellow) if yellow else
           min(rims, key=lambda o: np.quantile(np.ptp(o.color, axis=1), .9)))
    offset = mug.size.mean()/2 - .004
    height = obs.table_z + mug.h - .029 + max(.112, max(r.h for r in rims) + .029)
    return Approach(np.r_[mug.xy + [offset, 0.], height], np.pi/2)


def _pot(obs, text):
    pots = [p for p in compound._parts(obs, .07, .17)
            if .009 < p.size[0] and p.size[1] < .026 and p.h > .115
            and np.ptp(p.points[:, 1]) > .065]
    if not pots:
        return None
    if re.search(r"\b(two|both)\b", text):
        stoves = bowls.locate(obs)["stove"]
        if len(stoves) != 1 or len(pots) != 2:
            return None
        pot = min(pots, key=lambda p: np.linalg.norm(p.xy - stoves[0][:2]))
    elif len(pots) == 1:
        pot = pots[0]
    elif "left" in text or "right" in text:
        pot = (min if "left" in text else max)(pots, key=lambda p: p.xy[1])
    else:
        return None
    reach = pot.points[:, 1] - pot.xy[1]
    handle = np.sign(reach[np.argmax(abs(reach))]) * .063
    return Approach(np.r_[pot.xy + [0., handle], obs.table_z + .68*pot.h + .22], np.pi/2)


def propose(obs, text):
    """Abstain on ambiguous sources. No secondary camera or target lookup."""
    if "mug" in text and ("plate" in text or ("microwave" in text and "close" in text)):
        if "red mug" not in text:
            return _cup(obs, text)
        return None
    probe = Preview(None)
    try:
        if "book" in text and ("caddy" in text or "compartment" in text):
            compound._book(obs, probe, text)
        elif "stove" in text and ("moka" in text or "pan" in text.split()):
            if re.search(r"\b(?:turn|switch)\s+(?:on|(?:the )?stove on)\b", text):
                fixtures.switch(obs, probe)
            elif "moka" in text:
                return _pot(obs, text)
    except Hover:
        arm, xyz, opening, yaw, _ = probe.args
        if arm == "right" and opening == 1:
            return Approach(xyz, yaw, probe.kw.get("pitch", 0.))
    return None
