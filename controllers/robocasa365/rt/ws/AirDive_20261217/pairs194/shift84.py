"""Single-process entry for a guarded, open-hand same-bar alignment probe.

Use alongside the frozen exclusion controller. Targets and measured hand
positions are the only temporal inputs. Geometry comes from the original
calibrated view and its proposal. There is no additional model call.
"""
import math
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
from airdive.geometry import crop
from airdive.planner import PlanningError
from primary import need
from scripts import fixture_routes as geom
import rescue71


def evidence(log, samples, hand, rail):
    """Test persistence in the physical tangent frame. No terminal scores."""
    if [x['phase'] for x in log] != ['approach', 'turn', 'prealign']:
        return None
    approach, turn, pre = log
    if not (len(samples)==35 and turn['steps']==pre['steps']==35 and
            approach['error_m']<=.0035 and turn['pitch']==.55 and pre['pitch']==1.04 and
            all(x['arm']=='right' and x['opening']==1 and x['aperture']>=.9 for x in log)):
        return None
    n = rail.inward
    t = np.cross(geom.UP,n)
    goal = rail.point-.12*n+.03*geom.UP
    if not (np.allclose(goal,pre['xyz'],rtol=0,atol=1e-9) and
            np.allclose(goal+.10*geom.UP,turn['xyz'],rtol=0,atol=1e-9)):
        return None
    for i, (step, arm, xyz, grip, yaw, pos, opening) in enumerate(samples):
        if not (step==pre['at_step']+i+1 and arm=='right' and grip==1 and
                yaw==rail.yaw and np.array_equal(xyz,pre['xyz']) and
                .9<=opening<=1. and np.isfinite(pos).all()):
            return None
    tail=np.array([s[-2] for s in samples[-11:]])
    if not (np.array_equal(tail[-1],hand.xyz) and hand.opening==samples[-1][-1]
            and np.array_equal(tail[-1],pre['actual'])):
        return None
    errs=tail-goal
    drift=float(np.linalg.norm(tail-tail[0],axis=1).max())
    tang=float(errs[-1]@t)
    turn_err=float((np.asarray(turn['actual'])-turn['xyz'])@t)
    if not (drift<.0035 and np.linalg.norm(errs[-1])>=np.linalg.norm(errs[0])
            and .018<=abs(tang)<=.045 and tang*turn_err>0
            and abs(turn_err)>=.018 and abs(turn_err-tang)<.011
            and abs(errs[-1]@n)<.018 and abs(errs[-1,2])<.018):
        return None
    return dict(turn_tangent_m=turn_err,tangent_m=tang,drift_m=drift,
                normal_m=float(errs[-1]@n),vertical_m=float(errs[-1,2]))


def alternative(o, plan, rail, hand, tang, report):
    """Require a connected cylinder across both the old and new finger sites."""
    n=rail.inward
    t=np.cross(geom.UP,n)
    radius=rail.width/2
    gap=rail.projection-radius
    need(abs(n[2])<1e-6 and abs(np.linalg.norm(n)-1)<1e-6 and
         .0045<radius<.018 and .04<gap<.08,'unsupported axis or gap')
    # A single bounded slide, never switching objects. Keep the diameter,
    # normal, yaw, depth and height of the accepted centre.
    shift=math.copysign(min(abs(tang),.020),tang)
    need(abs(tang-shift)<.018,'lateral residual too large')
    new=replace(rail,point=rail.point+shift*t)
    reach=float(np.linalg.norm(new.point-o.arms['right'].xyz))
    need(reach<.95,'new section out of reach')
    cloud,valid=crop(o.camera,(0,0,1000,1000))
    delta=cloud-rail.point
    u,d,z=delta@t,delta@n,delta[:,:,2]
    at=u-shift
    strip=valid&(abs(z)<radius+.003)&(abs(d)<radius+.002)&(abs(u)<abs(shift)+.018)
    count,cc,stats,_=cv2.connectedComponentsWithStats(strip.astype('uint8'))
    ids=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=3]
    need(len(ids)==1,'split or missing spine')
    rod=cc==ids[0]
    yy,xx=np.where(rod)
    h,w=valid.shape
    x0,y0,x1,y1=np.asarray(plan.source)*[w,h,w,h]/1000
    need(((xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1)).all(),'model does not cover spine')
    need(min(xx.min(),w-1-xx.max(),yy.min(),h-1-yy.max())>=3,'clipped spine')
    need((rod&(abs(u)<.012)).sum()>=12 and np.max(np.diff(np.sort(u[rod])))<.006,
         'unsupported centre or discontinuous spine')
    pad=rod&(abs(at)<.012)
    need(pad.sum()>=14 and np.ptp(at[pad])>=.018 and np.ptp(z[pad])>.005 and
         np.ptp(d[pad])>.004 and all((pad&(sign*at>.004)).sum()>=3 for sign in (-1,1)),
         'insufficient finger footprint')
    # Cross-section is an independent consistency test, never a source of
    # unbounded translations or a way to relax the grip tolerance.
    q=np.c_[d[pad],z[pad]]
    (x,y,k),_,rank,_=np.linalg.lstsq(np.c_[2*q,np.ones(len(q))],np.sum(q*q,axis=1),rcond=None)
    r=math.sqrt(max(0.,k+x*x+y*y))
    err=abs(np.linalg.norm(q-[x,y],axis=1)-r)
    rms=float(np.sqrt(np.mean(err**2)))
    need(rank==3 and .0045<r<.018 and abs(r-radius)<.002 and math.hypot(x,y)<.002
         and err.max()<.003 and rms<.0015,'different section')
    counts=[]
    for sign in (-1,1):
        band=valid&(abs(d-gap)<.004)&(abs(at)<.025)&(sign*z>.018)&(sign*z<.060)
        need(band.sum()>=16 and np.ptp(d[band])<.002 and at[band].min()<-.018
             and at[band].max()>.018,'backing missing')
        counts.append(int(band.sum()))
    zone=valid&(abs(z)<.055)&(abs(at)<.018)&(d<gap-.004)
    need(not (zone&~rod).any(),'post or foreground in finger sweep')
    # Keep the full open approach in visible free space before considering
    # any insertion. A depth image cannot establish full-body clearance.
    p=hand.xyz
    v=new.point-.06*n-p
    need(.03<np.linalg.norm(v)<.12,'unsupported free approach')
    frac=np.clip((cloud-p)@v/(v@v),0.,1.)
    clearance=float(np.linalg.norm((cloud-p)-frac[:,:,None]*v,axis=2)[valid].min())
    need(clearance>=.05,'obstructed approach')
    # Use the existing wrist tilt allowance with a further 2 mm reserve.
    tilt=min(.36,(gap-.012-geom.PAD-.002)/.04)
    need(.0<tilt<=.36,'insufficient finger gap')
    pitch=math.pi/2-tilt
    report.update(shift_m=shift,axis_error_m=abs(tang-shift),reach_m=reach,
                  pad_pixels=int(pad.sum()),spine_pixels=int(rod.sum()),
                  local_radius_m=r,section_rms_m=rms,centre_error_m=math.hypot(x,y),
                  backing_pixels=counts,clearance_m=clearance,gap_m=gap,pitch=pitch)
    return new,pitch


def follow(servo,rail,pitch):
    """One alternative alignment replaces the standard alignment, without a retry."""
    n=rail.inward
    def go(p,grip,phase,limit):
        return geom.move(servo,rail,p,grip,phase,limit,pitch)
    aim=rail.point-.06*n
    hand=go(aim,1.,'align',36)
    if servo.done:return
    need(hand.opening>=.9 and np.linalg.norm(hand.xyz-aim)<=.011,'probe off handle axis')
    tip=rail.point+geom.PAD*(math.sin(pitch)*n-math.cos(pitch)*geom.UP)
    hand=go(tip,1.,'insert',26)
    if servo.done:return
    need(hand.opening>=.9 and np.linalg.norm(hand.xyz-tip)<=.011,'probe tip offset too large')
    need(servo.env.max_steps-servo.env.steps>=48,'insufficient pinch budget')
    hand=go(tip,0.,'pinch',28)
    for _ in range(20):
        if servo.done or servo.env.max_steps-servo.env.steps<20:break
        gap=.08*hand.opening
        need(.3*rail.width<gap<min(.065,2*rail.width+.006),'handle grip unconfirmed')
        previous=hand.xyz.copy()
        along=(previous-tip)@n
        need(np.linalg.norm(previous-tip-along*n)<=.015,'grip deviated from pull axis')
        hand=go(tip+(along-.02)*n,0.,'pull',12)
        if (previous-hand.xyz)@n<.004:break
    if not servo.done:go(hand.xyz.copy(),1.,'release',12)


def execute(servo,o,pending,detail,*,enabled):
    """Drop-in replacement for primary.execute in one isolated episode."""
    if not enabled:
        return rescue71.execute(servo,o,pending,detail,enabled=True)
    samples=[]
    move,pull=geom.move,geom.pull_drawer
    def measured(s,r,p,g,phase,limit,pitch):
        if phase!='prealign' or s is not servo:
            return move(s,r,p,g,phase,limit,pitch)
        step=s.env.step
        def record(target):
            done=step(target)
            arm=s.env.proprio()['right']
            samples.append((s.env.steps,target.arm,target.xyz.copy(),target.opening,
                            target.yaw,arm.xyz.copy(),float(arm.opening)))
            return done
        with patch.object(s.env,'step',record):
            return move(s,r,p,g,phase,limit,pitch)
    def revised(s,rail,*,approached=False):
        if not approached or s is not servo or s.done or not samples:
            return pull(s,rail,approached=approached)
        hand=s.env.proprio()['right']
        info=evidence(s.log,samples,hand,rail)
        if info is None:
            return pull(s,rail,approached=approached)
        detail['same_bar']=info
        info.update(at_step=s.env.steps,accepted=False)
        try:
            need(s.env.steps==samples[-1][0] and s.env.max_steps-s.env.steps>=110,
                 'stale sample or insufficient budget')
            new,pitch=alternative(o,pending.result(),rail,hand,info['tangent_m'],info)
        except (PlanningError,ArithmeticError,TypeError,ValueError,IndexError,AttributeError,
                np.linalg.LinAlgError,cv2.error) as exc:
            info['declined']=str(exc)
            return pull(s,rail,approached=approached)
        info['accepted']=True
        return follow(s,new,pitch)
    with patch.object(geom,'move',measured),patch.object(geom,'pull_drawer',revised):
        return rescue71.execute(servo,o,pending,detail,enabled=True)
