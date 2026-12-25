"""Offline kitchen language and drawer prototype. No task IDs or scene-state input."""
from dataclasses import dataclass, replace
from functools import partial
import math
import re
from unittest.mock import patch

import cv2
import numpy as np

from airdive.geometry import crop
from airdive.planner import PlanningError, check_box
from airdive_casa import adapter
from scripts.kitchen_retry import tilted_action


@dataclass(frozen=True)
class Intent:
    name: str
    source: str = ""
    destination: str = ""
    relation: str = ""


def parse(text):
    text = re.sub(r"^(please|kindly) ", "", " ".join(text.lower().split()))
    clause = re.split(r"[.;]|\bthen\b|,\s+(?=pick|move|place|put|open|close|turn)", text)[0]
    if re.match(r"^(navigate|drive|go|travel|move the robot)\b", clause):
        return Intent("base")
    if re.match(r"^(tap|press|push down)\b", clause):
        return Intent("press")
    match = re.match(r"^(?:fully )?(open|close|shut|pull out|slide open)\s+(.+)$", clause)
    if match:
        verb, subject = match.groups()
        opening = verb in ("open", "pull out", "slide open")
        if re.search(r"\bdrawers?\b", subject):
            return Intent("drawer_pull" if opening else "drawer_push", subject)
        if "lid" in subject:
            return Intent("lid", subject)
        if "head" in subject or "mixer" in subject:
            return Intent("pivot", subject)
        if re.search(r"\b(doors?|cabinet|oven|refrigerator|fridge|microwave)\b", subject):
            return Intent("hinge_pull" if opening else "hinge_push", subject)
        return Intent("articulated", subject)
    if re.match(r"^(turn|twist|rotate)\b", clause):
        return Intent("rotate", clause)
    match = re.fullmatch(
        r"(?:pick(?: up)?|take|grab|lift) (.+?)(?: from (.+?))?(?:,? and |,\s*)"
        r"(?:place|put|set|drop|move) (?:it |them )?"
        r"(on top of|under|inside of|inside|into|onto|on|in|to) (.+)", clause)
    if match:
        obj, location, relation, receiver = match.groups()
        if re.search(r"\band\b|\bboth\b", obj) or " and " in receiver:
            return Intent("sequence")
        return Intent("transfer", obj, receiver, relation)
    return Intent("generic")


def guard(text, plan):
    """Check the language and both rectangles before admitting contact."""
    intent = parse(text)
    if intent.name not in ("generic", "press", "transfer"):
        raise PlanningError("needs " + intent.name + " controller")
    if intent.name=="transfer" and plan.action != "pick":
        raise PlanningError("expected a transfer")
    if intent.name=="press" and plan.action != "press":
        raise PlanningError("expected a press")
    if plan.action=="press" and intent.name!="press":
        raise PlanningError("unconfirmed pressing intent")
    boxes = [plan.source]
    if plan.action in ("pick", "pull", "push"):
        boxes.append(plan.destination)
    for b in boxes:
        left,top,right,bottom = check_box(list(b))
        if (right-left)*(bottom-top)>.85*1000**2:
            raise PlanningError("whole-image grounding")
    if plan.action=="pick" and plan.source==plan.destination:
        raise PlanningError("indistinguishable source and destination")
    return intent


@dataclass(frozen=True)
class Rail:
    point: np.ndarray
    inward: np.ndarray
    yaw: float
    width: float
    projection: float


def fit_rail(frame, box):
    """Recover a bar protruding from a vertical front by local RGB-D geometry."""
    rect = np.array(check_box(list(box)),dtype=float)
    h,w=frame.depth.shape
    left,top,right,bottom=rect*np.array([w,h,w,h])/1000.
    bw,bh=right-left,bottom-top
    if min(bw,bh)<4 or bw>.75*w or bh>.75*h:
        raise PlanningError("expected a visible handle, not a whole panel")
    cloud,valid=crop(frame,(0,0,1000,1000))
    y,x=np.ogrid[:h,:w]
    roi=(x>=left)&(x<right)&(y>=top)&(y<bottom)
    pad=max(10,min(bw,bh)*1.5)
    surround=(x>=left-pad)&(x<=right+pad)&(y>=top-pad)&(y<=bottom+pad)&~roi
    world=cloud[valid&surround]
    if len(world)<80:
        raise PlanningError("unsupported panel")
    for bound in (.02,.008,.004,None):
        if len(world)<55:
            raise PlanningError("no consistent panel")
        center=np.median(world,axis=0)
        variance,axes=np.linalg.eigh(np.cov(world.T))
        inward=axes[:,0]
        distances=(world-center) @ inward
        if bound:
            world=world[abs(distances-np.median(distances))<bound]
    if abs(inward[2])>.20 or variance[0]>.003**2 or variance[1]<.015**2:
        raise PlanningError("vertical support not reliable")
    ray=center-frame.T[:3,3]
    if inward@ray<0:
        inward=-inward
    if inward @ ray < .6*np.linalg.norm(ray):
        raise PlanningError("edge-on front")
    projected=(center-cloud)@inward
    mask=valid&roi&(projected>.012)&(projected<.085)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    options=[]
    for index in range(1,n):
        if stats[index,cv2.CC_STAT_AREA]<30:
            continue
        pts=cloud[labels==index]
        ref=np.median(pts,axis=0)
        variance,axes=np.linalg.eigh(np.cov(pts.T))
        along=axes[:,-1]
        if abs(along@inward)>.22:
            continue
        across=np.cross(along,inward)
        across/=np.linalg.norm(across)
        length=np.ptp(np.quantile(pts @ along,[.03,.97]))
        width=np.ptp(np.quantile(pts @ across,[.03,.97]))
        if not (.055<length<.50 and .005<width<.048 and length>3*width):
            continue
        # Measure the bar where the fingers will actually close. Include the
        # end supports only in length, not in the grasp diameter or depth.
        mid=pts[np.abs((pts-ref)@along)<min(.022,.2*length)]
        if len(mid)<24:
            continue
        width=np.ptp(np.quantile(mid@across,[.03,.97]))
        if not .005<width<.048:
            continue
        ref=np.median(mid,axis=0)
        projection=float((center-ref) @ inward)
        if projection<.5*width+.014:
            continue
        # Convert the measured leading edge to an estimated finger midpoint.
        point=ref+.5*width*inward
        yaw=math.atan2(inward[1],inward[0])
        if abs(along[2])<.25:
            yaw-=math.pi/2
        elif abs(along[2])<.94:
            continue
        direction=inward.copy()
        direction[2]=0.
        direction/=np.linalg.norm(direction)
        options.append(Rail(point,direction,yaw,float(width),projection))
    if len(options)!=1:
        raise PlanningError("missing or ambiguous handle")
    return options[0]


# Panda grip site is 97 mm in front of palm. The pad centre is 3.6 mm behind the grip site.
PALM=.097
PAD=.0036
UP=np.array([0.,0.,1.])


def move(servo,rail,point,grip,phase,limit,pitch):
    action=partial(tilted_action,axis=np.cross(UP,rail.inward),pitch=pitch)
    before=len(servo.log)
    try:
        with patch.object(adapter,"action",action):
            servo.move("right",point,grip,rail.yaw,phase,dwell=16 if phase=="pinch" else 5,
                       limit=limit,tolerance=.0035)
    finally:
        if len(servo.log)>before:
            servo.log[-1]["pitch"]=float(pitch)
    return servo.env.proprio()["right"]


def preapproach(servo,rail):
    # Move laterally with vertical hand first. Transfer above countertop,
    # and start turning outside the fascia once there is lateral clearance.
    point=rail.point-.12*rail.inward+.26*UP
    travel=np.max(abs(point-servo.env.proprio()["right"].xyz))
    limit=int(np.clip(18+np.ceil(travel/.009),25,90))
    neutral=replace(rail,yaw=math.atan2(rail.inward[1],rail.inward[0]))
    move(servo,neutral,point,1.,"approach",limit,0.)
    if not servo.done:
        move(servo,rail,point-.13*UP,1.,"turn",35,.55)
    if not servo.done:
        move(servo,rail,point-.23*UP,1.,"prealign",35,1.04)


def pull_drawer(servo, rail, *, approached=False):
    """Pitch only in free space. Require measured progress and grip during a short pull."""
    if not approached:
        preapproach(servo,rail)
    if servo.done:
        return
    pitch=math.pi/2
    inward=rail.inward
    align=rail.point-.06*inward
    try:
        hand=move(servo,rail,align,1.,"align",36,pitch)
    except PlanningError:
        hand=servo.env.proprio()["right"]
        if np.linalg.norm(hand.xyz-align)>.075 or servo.done:
            raise
    miss=hand.xyz-align
    if not servo.done and miss[2]>.008 and np.linalg.norm(miss[:2])<.018:
        # A residual in free space can occur near a joint limit. Tilt only within the
        # gap behind the grip, allowing for the larger forward reach of the upper finger.
        clearance=rail.projection-.5*rail.width-.012-PAD
        safe=float(np.clip(clearance/.04,.0,.36))
        pitch-=min(safe,math.atan2(miss[2],PALM))
        hand=move(servo,rail,align,1.,"correct pitch",24,pitch)
    if servo.done:
        return
    if np.linalg.norm(hand.xyz-align)>.011:
        raise PlanningError("off handle axis")
    goal=rail.point+PAD*(math.sin(pitch)*inward-math.cos(pitch)*UP)
    hand=move(servo,rail,goal,1.,"insert",26,pitch)
    if servo.done:
        return
    if np.linalg.norm(hand.xyz-goal)>.011:
        raise PlanningError("tip offset too large")
    hand=move(servo,rail,goal,0.,"pinch",28,pitch)
    for _ in range(20):
        if servo.done or servo.env.max_steps-servo.env.steps<20:
            break
        gap=.08*hand.opening
        if not .3*rail.width<gap<min(.065,2.*rail.width+.006):
            raise PlanningError("handle grip unconfirmed")
        previous=hand.xyz.copy()
        along=(previous-goal)@inward
        if np.linalg.norm(previous-goal-along*inward)>.015:
            raise PlanningError("grip deviated from pull axis")
        hand=move(servo,rail,goal+(along-.02)*inward,0.,"pull",12,pitch)
        if (previous-hand.xyz)@inward<.004:
            break
    if not servo.done:
        move(servo,rail,hand.xyz.copy(),1.,"release",12,pitch)

