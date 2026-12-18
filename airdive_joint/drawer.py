"""Grasp the near rim, then center the bowl in the visible drawer opening."""
from unittest.mock import patch
import numpy as np
from airdive_v3 import fixtures, bowls

def handle(obs, servo, text, events):
    if not all(x in text for x in ('bottom','drawer','bowl')):
        return fixtures.handle(obs, servo, text)
    bars = fixtures.handles(obs)
    transfer = bowls.transfer
    def near(controller, src, dst, **kwargs):
        h = bars[0]
        closed = float(np.median([p[1] for p in bars]))
        spread = closed - h[1]
        adjusted = dst.copy()
        # The lower handle stands proud of the panel. Use the midpoint
        # between the panel and the next handle, leaving the wrist outside.
        if .105 < abs(spread) < .23:
            adjusted[1] = h[1] + .5 * spread + np.sign(spread) * .009
        events.append(dict(near_rim=True, exposed=abs(spread), shift_y=float(adjusted[1]-dst[1])))
        return transfer(controller, src, adjusted, side=1, yaw=np.pi/2)
    with patch.object(bowls,'transfer',near):
        return fixtures.handle(obs, servo, text)
