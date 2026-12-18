"""Bounded elevated visual approach followed by mandatory fresh RGB-D verification."""
from __future__ import annotations
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
from airdive.api import Target
from airdive.planner import PlanningError
from airdive_v2.servo import Tilt
from . import libero_source_step as first, libero_snapshot as snapshot, libero_overlap as original


def sparse_obstacles(obs):
    """Coarse surface samples in the swept height band, not an occupancy map."""
    c = obs.camera
    d = c.depth[::3, ::3]
    y, x = np.nonzero(np.isfinite(d) & (d > 0))
    rays = np.column_stack((3*x, 3*y, np.ones_like(x)))
    points = (rays @ (c.T[:3,:3] @ np.linalg.inv(c.K)).T) * d[y,x,None] + c.T[:3,3]
    z = points[:,2] - obs.table_z
    return points[(z > .05) & (z < .42)]


def blocked(cloud, hand, waypoint):
    """Check the observed band around the next few cm of an open approach."""
    delta = waypoint-hand
    look = hand + delta * min(1.,.035/max(1e-9,np.linalg.norm(delta)))
    lo, hi = min(hand[2],look[2])-.045, max(hand[2],look[2])+.018
    xy = cloud[(cloud[:,2] >= lo)&(cloud[:,2] <= hi), :2]
    return any(np.count_nonzero(np.sum((xy-q[:2])**2, axis=1) < .052**2) >= 3
               for q in (hand,look))


def advance(servo, p, obs, info):
    env=servo.env
    if env.steps or servo.done or env.max_steps<2:
        return
    goal=Target("right",p.xyz.copy(),1.,float(p.yaw))
    use=Tilt(env,p.pitch) if p.pitch else env
    state=env.proprio()["right"]
    origin=state.xyz.copy()
    initial=distance=float(np.linalg.norm(origin-p.xyz))
    cloud=sparse_obstacles(obs)
    stop="step bound"
    n=0
    travel=last=0.
    while n < min(12,env.max_steps-1):
        if not np.isfinite([*state.xyz,state.opening]).all():
            raise PlanningError("invalid proprioception")
        if state.opening < .8 or state.xyz[2]<obs.table_z+.125:
            stop="clearance"
            break
        if distance<=.014:
            stop="near waypoint"
            break
        # A scalar translation budget does not cover a wrist turning across
        # the line of sight. Require secondary confirmation after one tick.
        if n and p.pitch != 0.:
            stop="tilt"
            break
        if n and travel+last>.052:
            stop="reach visibility budget"
            break
        if blocked(cloud,state.xyz,p.xyz):
            stop="observed obstacle"
            break
        if n==0:
            entry=dict(phase="elevated reach",arm="right",xyz=p.xyz.tolist(),opening=1.,
                       yaw=float(p.yaw),pitch=float(p.pitch),at_step=0,
                       start_ms=(perf_counter()-servo.start)*1000)
            servo.log.append(entry)
        previous_xyz=state.xyz.copy()
        before=env.steps
        servo.done=use.step(goal)
        if env.steps!=before+1:
            raise RuntimeError("invalid native reach step")
        n+=1
        state=env.proprio()["right"]
        last=float(np.linalg.norm(state.xyz-previous_xyz))
        travel+=last
        prev,distance=distance,float(np.linalg.norm(state.xyz-p.xyz))
        entry.update(steps=n,error_m=distance,actual=state.xyz.tolist(),
                     aperture=float(state.opening),end_ms=(perf_counter()-servo.start)*1000)
        if servo.done or prev<=distance:
            stop="done" if servo.done else "lost progress"
            break
    info.update(step=bool(n),prefix_steps=n,stop=stop,origin_xyz=origin.tolist(),
                distance_gain_m=initial-distance,path_m=travel)
    if n:
        info.update(exact=False,confirmed=False)
        servo.prefix=(p,n)


@contextmanager
def stride():
    inspect=original.assess
    active=None
    info={"step":False,"prefix_steps":0}

    class Continue(original.evaluate.Continuation):
        prefix=None

        def __init__(self,*args,**kw):
            nonlocal active
            super().__init__(*args,**kw)
            active=self

        def move(self,arm,xyz,opening,yaw,phase,**kw):
            pair,self.prefix=self.prefix,None
            if pair is not None:
                p,n=pair
                if not(info["confirmed"] and self.env.steps==n and
                       arm=="right" and opening==1. and yaw==p.yaw and
                       kw.get("pitch",0.)==p.pitch and np.array_equal(xyz,p.xyz)):
                    raise PlanningError("elevated reach and full view disagree")
                dwell,limit,tol=kw.get("dwell",0),kw.get("limit",36),kw.get("tolerance",.008)
                if limit<n:
                    raise PlanningError("reach exceeds approved limit")
                info["exact"]=True
                kw.update(dwell=max(0,dwell-n),limit=limit-n)
                error=self.log[-1]["error_m"]
                if limit==n or (dwell<=n and error<=tol):
                    if error>.045:
                        raise PlanningError("elevated reach stalled")
                    return
            return super().move(arm,xyz,opening,yaw,phase,**kw)

    def verify(obs,env,text):
        if active is not None and active.env is env and env.steps==0:
            p=first.proposed(obs,text)
            if p is not None:
                advance(active,p,obs,info)
                if active.done:
                    return None,{"extra_view":False}
        direct,evidence=inspect(obs,env,text)
        if info["step"]:
            if direct!="compound" or not evidence.get("extra_view"):
                raise PlanningError("elevated reach needs full secondary confirmation")
            info["confirmed"]=True
        return direct,evidence

    with patch.object(original.evaluate,"Continuation",Continue),patch.object(original,"assess",verify):
        yield info


def episode(job,planner,pace,*,registry,dispatch):
    if job.get("variant","base") not in {"base","pro"} or registry!="transfer" or dispatch!="overlap":
        raise ValueError("only paced Base and PRO transfer overlap is supported")
    with snapshot.reuse() as frame,stride() as info:
        r=snapshot._episode(job,planner,pace,registry=registry,dispatch=dispatch)
        r.update(source_prefix=info,same_step_reuse=frame.hits)
        return r


def fingerprint(*args,**kw):
    return sha256(bytes.fromhex(first.fingerprint(*args,**kw))+Path(__file__).read_bytes()).hexdigest()
