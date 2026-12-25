"""Single-thread candidate used ONLY for development after a certified same-bar transfer.

Pose targets change in horizontal bearing only. No detector, planner, radius,
command clock, step count, opening schedule or image change.
"""
import math
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from airdive.geometry import crop
from airdive.planner import PlanningError
from scripts import fixture_routes as geom
import shift84

def require(value, message):
    if not value:raise ValueError(message)

def heading(rail,pitch,origin,shift):
    n=rail.inward
    up=geom.UP
    t=np.cross(up,n)
    require(np.shape(n)==np.shape(origin)==np.shape(rail.point)==(3,) and
            np.isfinite([*n,*origin,*rail.point,rail.yaw,pitch,shift]).all(),'nonfinite')
    require(abs(n[2])<1e-8 and abs(np.linalg.norm(n)-1)<1e-8 and
            np.linalg.norm([-math.sin(rail.yaw)-n[0],math.cos(rail.yaw)-n[1]])<1e-8,'frame')
    require(0<abs(shift)<=.020 and 1.04<=pitch<=math.pi/2 and math.pi/2-pitch<=.36+1e-12,'bounds')
    z=rail.point-shift*t
    # Refuse to change an approach unless the confirmed slide increases both
    # lateral demand and initial hand-to-goal distance.
    along=float((z-origin)@t)
    earlier=float(np.linalg.norm(z-origin))
    later=float(np.linalg.norm(rail.point-origin))
    require(along*shift>0 and earlier<later<.95,'slide did not increase reach')
    # Both a half-open finger offset and a possible pad advance must fit within
    # one existing position tolerance. The same-bar grasp location never moves.
    carrier=geom.PALM*math.sin(pitch)
    pad=.04*abs(math.cos(pitch))+geom.PAD*math.sin(pitch)
    sine=math.copysign(min(abs(shift)/carrier,.0035/pad),shift)
    require(0<abs(sine)<1,'bearing')
    angle=math.asin(sine)
    axis=math.cos(angle)*n+sine*t
    candidate=replace(rail,inward=axis,yaw=rail.yaw+angle)
    nominal=rail.point-.06*n-geom.PALM*(math.sin(pitch)*n-math.cos(pitch)*up)
    steered=rail.point-.06*n-geom.PALM*(math.sin(pitch)*axis-math.cos(pitch)*up)
    require(np.linalg.norm(steered-origin)<np.linalg.norm(nominal-origin) and
            abs(shift-carrier*sine)<abs(shift) and .011+pad*abs(sine)<.018,'palm demand or sweep')
    return candidate,dict(angle_rad=angle,projection_m=carrier*sine,finger_and_pad_m=abs(sine)*pad,
              unshifted_reach_m=earlier,shifted_reach_m=later,
              nominal_distance_m=float(np.linalg.norm(nominal-origin)),steered_distance_m=float(np.linalg.norm(steered-origin)))

def sweep(points,start,end,normal,angle,pitch):
    """Bound distance from visible points to a nominal swept palm rectangle.

    A bound on the camera projection, not on actual collision/reachability.
    The native controller determines the motion. No new sensor sample is taken.
    """
    require(points.ndim==2 and points.shape[1]==3 and len(points)>0 and
            np.isfinite(points).all() and np.isfinite([*start,*end,*normal,angle,pitch]).all(),'points')
    path=end-start;up=geom.UP;t=np.cross(up,normal)
    length=float(np.linalg.norm(path));radius=math.hypot(geom.PALM,.04)
    require(.03<length<.12 and abs(np.linalg.norm(normal)-1)<1e-8 and abs(normal[2])<1e-8,'pose')
    # Pruning cannot hide any points within 50 mm of any rectangle on this sweep.
    points=points[np.linalg.norm(points-end,axis=1)<=length+radius+.051]
    require(len(points)>0,'no local depth support')
    speed=length+radius*(abs(angle)+abs(pitch-1.04))
    stack=[(0.,1.,0)]
    lower=.051
    seen=0
    while stack:
        left,right,level=stack.pop()
        f=(left+right)*.5
        phi=f*angle;theta=1.04+(pitch-1.04)*f
        d=math.cos(phi)*normal+math.sin(phi)*t
        fwd=math.sin(theta)*d-math.cos(theta)*up
        close=math.cos(theta)*d+math.sin(theta)*up
        q=points-(start+f*path)
        q-=np.clip(q@fwd,-geom.PALM,0)[:,None]*fwd+np.clip(q@close,-.04,.04)[:,None]*close
        gap=float(np.sqrt((q*q).sum(axis=1).min()))
        seen+=1
        require(gap>=.050 and seen<=512,'insufficient swept clearance')
        bound=gap-.5*(right-left)*speed
        if bound>=.050:lower=min(bound,lower)
        else:
            require(level<16,'unresolved sweep')
            stack.extend([(left,f,level+1),(f,right,level+1)])
    return dict(visible_lower_bound_m=lower,samples=seen)

def propose(obs,hand,rail,pitch,detail,log,step,left):
    info=detail.get('same_bar')
    if not info or not info.get('accepted'):return None
    require([m['phase']for m in log]==['approach','turn','prealign'] and
            log[-1]['pitch']==1.04 and info['at_step']==step==log[-1]['at_step']+log[-1]['steps'] and
            np.array_equal(hand.xyz,log[-1]['actual']) and hand.opening==log[-1]['aperture'] and
            hand.opening>=.9 and left>=110,'stale prealignment')
    require(info['pitch']==pitch and info['clearance_m']>=.05 and
            info['axis_error_m']<.018 and info['centre_error_m']<.002 and
            info['pad_pixels']>=14 and abs(info['gap_m']-rail.projection+.5*rail.width)<1e-9,'unsupported transfer')
    candidate,report=heading(rail,pitch,obs.arms['right'].xyz,info['shift_m'])
    cloud,valid=crop(obs.camera,(0,0,1000,1000))
    report.update(sweep(cloud[valid],hand.xyz,rail.point-.06*rail.inward,rail.inward,report['angle_rad'],pitch))
    report.update(at_step=step,original_yaw=rail.yaw,adjusted_yaw=candidate.yaw,inward=candidate.inward.tolist())
    return candidate,report

def execute(servo,o,pending,detail,*,enabled):
    """Replace the 84 follow-up on a verified slide; all safety checks remain."""
    if not enabled:return shift84.execute(servo,o,pending,detail,enabled=True)
    old=shift84.follow
    def steer(s,rail,pitch):
        if s is not servo or s.done:return old(s,rail,pitch)
        hand=s.env.proprio()['right']
        try:
            candidate=propose(o,hand,rail,pitch,detail,s.log,s.env.steps,s.env.max_steps-s.env.steps)
        except (ValueError,ArithmeticError,TypeError,IndexError,KeyError,AttributeError):
            candidate=None
        if candidate is None:return old(s,rail,pitch)
        bearing,report=candidate;detail['bearing104']=report
        move=geom.move
        def orient(s0,r0,point,grip,phase,limit,tilt):
            if s0 is s and r0 is rail:
                require(phase in ('align','insert','pinch','pull','release')and tilt==pitch,'motion scope')
                r0=bearing
            return move(s0,r0,point,grip,phase,limit,tilt)
        # Keep the original point, pull axis, angle of pitch and every existing guard.
        with patch.object(geom,'move',orient):return old(s,rail,pitch)
    with patch.object(shift84,'follow',steer):
        return shift84.execute(servo,o,pending,detail,enabled=True)
