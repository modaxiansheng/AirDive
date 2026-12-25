"""Single-view drawer review. New commands only after a supported geometric refusal."""
from dataclasses import replace
from unittest.mock import patch
import math

import cv2
import numpy as np

import primary
import reveal
import candidate59
from airdive.geometry import crop
from airdive.planner import PlanningError
from scripts import fixture_routes as geom
from primary import need
from policy import check_proposal
from selection import side_for

SPARSE = ('missing local fascia', 'incomplete vertical backing')
EDGE = 'proposal does not cover the bar'


def connected(mask, minimum):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    large = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= minimum]
    need(len(large) == 1, 'no unique connected strip')
    return labels == large[0]


def rim(o, plan, evidence):
    """Confirm a thin, connected, visible rod edge inside the original box, without enlarging it."""
    check_proposal(plan)
    need(plan.action == 'press' and side_for(o.instruction) in (-1, 1), 'not a signed opener')
    info = {}
    rail, mask = primary.fit(o, info)
    # Keep every geometric test of the full (not occluded) bar.
    need(info['horizontal_regions'] == 1 and info['residual_m'] < .001 and
         info['visible'] >= 30 and rail.projection - rail.width / 2 > .025, 'weak full bar')
    x, y, x1, y1 = np.asarray(plan.source, float) * 256 / 1000.
    need(.0 < (x1-x)*(y1-y) < .25*256**2, 'diffuse proposal')
    iy, ix = np.ogrid[:256, :256]
    locked = mask & (ix >= x) & (ix < x1) & (iy >= y) & (iy < y1)
    need(8 <= 1*locked.sum() < mask.sum() / 2, 'not a narrow match')
    strip = connected(locked, 8)
    need(np.array_equal(strip, locked), 'detached rim fragments')
    cloud, valid = crop(o.camera, (0,0,1000,1000))
    delta = cloud - rail.point
    u = delta @ np.cross(geom.UP, rail.inward)
    depth = delta @ rail.inward
    h = delta[:, :, 2]
    span = info['span_m']
    radius = .5 * rail.width
    # Generalized cylinder: check a visible rim with direct support up to the finger footprint.
    radial = abs(np.hypot(depth,h) - radius)
    focus = strip & (abs(u)<.025) & (radial<.002)
    need(np.ptp(u[strip]) >= max(.025, span/3) and abs(h[strip]).max() <= radius+.002 and
         np.ptp(depth[strip]) < .012 and (depth[strip]<.002).all(), 'inconsistent rim segment')
    need(focus.sum()>=4 and abs(u[focus]).min() < .010 and np.ptp(u[focus])>.010, 'rim misses finger')
    # A broad proposal elsewhere cannot authorise motion. Its boundary must touch the
    # projected physical cap, with only half a pixel allowed for centre quantisation.
    cam = (rail.point - o.camera.T[:3,3]) @ o.camera.T[:3,:3]
    need(cam[2] > .1, 'invalid contact projection')
    px, py, _ = o.camera.K @ cam / cam[2]
    pix = radius * min(o.camera.K[0,0],o.camera.K[1,1]) / cam[2]
    gap = max(y-py, py-y1, 0.)
    need(x <= px < x1 and 0. < gap <= pix+.50, 'no rim intersection at pinch')
    pad = mask & (abs(u)<.012)
    need(pad.sum()>=12 and np.ptp(u[pad])>=.018 and np.ptp(h[pad])>.005 and
         max(radial[pad]) < .002 and all((pad & (sign*u>.004)).sum()>=3 for sign in (-1,1)),
         'unsupported pinch point')
    # Recheck local panel consistency at the measured depth on both sides of the grip.
    bands=[]
    for sign in (-1,1):
        support = valid & (abs(depth-(rail.projection-radius))<.004) & (abs(u)<span*.5)
        slab = connected(support & (sign*h>.018) & (sign*h<.06),16)
        need(np.ptp(u[slab]) >= .75*span and np.ptp(depth[slab])<.002 and
             min(u[slab]) < -.012 and max(u[slab])>.012,'unsupported local panel')
        bands.append(int(slab.sum()))
    need(not (valid & (abs(u)<.02) & (abs(h)<.05) & (depth<-.012)).any(),
         'obstruction in front of rod')
    high = rail.point - .12*rail.inward + .26*geom.UP
    hand = o.arms['right']
    need(hand.opening >= .4 and high[2] > o.table_z+.08,'unsafe observation pose')
    reveal.clear(cloud,valid,hand.xyz,high)
    evidence.update(visible=int(mask.sum()), strip=int(strip.sum()),focus=int(focus.sum()),
                    along_m=float(np.ptp(u[strip])), span_m=span, rms_m=info['residual_m'],
                    gap_px=float(gap), projected_radius_px=float(pix), pad=int(pad.sum()),
                    pad_max_m=float(max(radial[pad])), bands=bands)
    return rail


def bridge(servo, rail, evidence):
    """Split a long return at a measured, high, open-hand waypoint on the same checked segment."""
    hand = servo.env.proprio()['right']
    high = rail.point - .12*rail.inward + .26*geom.UP
    length = float(np.linalg.norm(high - hand.xyz))
    need(hand.opening >= .8 and .03 < length < .94, 'unexpected high return')
    if length <= .60:
        return
    mid = (hand.xyz + high) / 2
    yaw = math.atan2(rail.inward[1], rail.inward[0])
    evidence['split_m'] = length/2
    after = geom.move(servo, replace(rail,yaw=yaw), mid, 1., 'bridge', 72, 0.)
    if servo.done:
        return
    need(after.opening>=.8 and np.linalg.norm(after.xyz-mid)<=.0035,
         'unconfirmed high waypoint')


def execute(servo, o, pending, detail, *, enabled):
    """Both arms run the legacy selector first. Refusal review is the only switch."""
    if not enabled:
        return reveal.execute(servo,o,pending,detail)
    views=[]
    observe=servo.env.observe
    def keep():
        result=observe()
        views.append(result)
        return result
    try:
        with patch.object(servo.env,'observe',keep):
            return reveal.execute(servo,o,pending,detail)
    except PlanningError as exc:
        failed=str(exc)
        if servo.done or detail['approved'] or failed not in (EDGE,*SPARSE):
            raise
        observed = detail.get('recovery')
        if failed == EDGE:
            if observed is not None or servo.env.steps or servo.log or views:
                raise
        elif not (observed and observed['admitted'] and not observed['contact'] and len(views)==1 and
                  servo.env.steps==observed['observed_step'] and len(servo.log)==1 and
                  servo.log[0]['phase']=='uncover' and servo.log[0]['error_m']<=.011):
            raise
        plan=pending.result()
        review=detail['rescue']=dict(refusal=failed, branch='rim' if failed==EDGE else 'backing', accepted=False)
        try:
            if failed == EDGE:
                rail=rim(o,plan,review)
            else:
                goal,n,front,box=reveal.prepare(o,plan,{})
                now = servo.env.proprio()['right']
                fresh=views[0]
                need(np.array_equal(now.xyz,fresh.arms['right'].xyz) and
                     np.linalg.norm(now.xyz-goal)<=.011 and now.opening>=.8 and
                     now.opening==fresh.arms['right'].opening,'unverified new hand')
                rail=candidate59.checked(o,fresh,plan,n,front,box,review)
                receipt=review['fresh']['backing_review']
                need(receipt['cause']==failed,'different backing rejection')
                need((review['direct_pixels']>=8 and 2*review['direct_pixels']>=review['registered']) or
                     receipt.get('proposal_support',0)>=8, 'no direct or backing support')
        except PlanningError as denied:
            review['declined']=str(denied)
            raise exc
        except (ArithmeticError,IndexError,ValueError,TypeError,AttributeError,np.linalg.LinAlgError,cv2.error):
            review['declined']='invalid review geometry'
            raise exc
    review['accepted']=True
    if failed!=EDGE:
        bridge(servo,rail,review)
        if servo.done: return
    geom.preapproach(servo,rail)
    if servo.done:return
    need(servo.env.proprio()['right'].opening>=.8,'hand not open after prealignment')
    geom.pull_drawer(servo,rail,approached=True)
