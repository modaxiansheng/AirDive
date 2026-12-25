"""Base retreat through public mobile actions and measured gripper displacements only."""
from time import perf_counter
import numpy as np
from tray import require,mesh,mm
from airdive.geometry import crop
from airdive.planner import PlanningError

def corridor(scene,a,b):
    # Orientation-independent horizontal bound for the measured open vertical tool.
    H,L,R=mesh()
    tool=np.concatenate([H,L-[.040,0.,0.],R+[.040,0.,0.]])
    radius=np.linalg.norm(tool[:,:2],axis=1).max()+.011
    z=scene[:,2]
    selected=(z>min(a[2],b[2])-.024)&(z<max(a[2],b[2])+.137)
    p=scene[selected,:2]
    d=b[:2]-a[:2]
    t=np.clip((p-a[:2])@d/max(1e-9,d@d),0.,1.)
    clearance=.50 if not len(p) else np.linalg.norm(p-a[:2]-t[:,None]*d,axis=1).min()
    return float(clearance-radius)

def path(obs,coords,high,log):
    frame=obs.camera
    P,v=crop(frame,(0,0,1000,1000))
    require(v.mean()>=.8 and np.sum(v&(frame.depth>.1)&(frame.depth<3.))>.7*v.size,'Initial frame invalid')
    pc=P[v]
    initial=obs.arms['right'].xyz
    axis=coords[4]-coords[3]
    require(abs(np.linalg.norm(axis)-.095)<1e-6 and abs(axis[2])<1e-6,'Unidentified insertion axis')
    forward=axis/.095
    standoff=float((coords[0]-initial)@forward)
    # A nearby target folds the elbow. Place the pinch approximately 65 mm in front
    # of the old neutral pose in base coordinates, without moving the grasp in world coordinates.
    log.update(initial_forward_mm=mm(standoff),axis=forward.tolist(),attempts=[],arm_start=initial.tolist(),above=high.tolist())
    if standoff>=.060:
        log['status']='unchanged'
        return None
    require(standoff>-.11,'Source not in forward workspace')
    # Steep poses fold the wrist earlier. Reserve planned deceleration space
    # in the observed scene without using state from the physical scorer.
    steep=log.get('pitch_rad',0.)>np.deg2rad(30)
    dist=float(np.clip(.165-standoff,.07,.14)if steep else np.clip(.065-standoff,.07,.15))
    lateral=np.cross([0.,0.,1.],forward)
    offset=float((coords[0]-initial)@lateral)
    side=bool(steep and standoff<0. and abs(offset)>.080)
    if side:
        dist=.120
        sg=-1. if offset>0. else 1.
        away=lateral*sg
        log.update(side_axis=away.tolist(),side_sign=sg,side_m=.095)
    buffer=.020 if steep else 0.
    log.update(overrun_reserve_mm=mm(buffer))
    for h in [.225,.235,.245,.255,.265]:
        start=high.copy();start[2]=obs.table_z+h
        if start[2]<high[2]-.001:continue
        end=start-dist*forward
        delta=corridor(pc,high,start),corridor(pc,start,end-buffer*forward)
        if side:
            far=end-buffer*forward
            delta+=tuple(k for tip in (end,far) for k in side_check(pc,tip,away,start))
        log['attempts'].append(dict(h_mm=mm(h),distance_mm=mm(dist),margin_mm=mm(delta)))
        if min(delta)<0:continue
        log.update(status='planned',start=start.tolist(),expected=end.tolist(),distance_mm=mm(dist))
        return pc,start,end,-forward,dist
    raise PlanningError('No observed clearance for mobile retreat')

def side_check(pc,origin,side,start):
    far=origin+.115*side
    return corridor(pc,origin-.035*side,far),corridor(pc,far,start),corridor(pc,origin,start)

def update(pc,high,start,end,axis,dist,actual,goal,log):
    move=actual-start
    shift=float(move@axis)
    drift=float(np.linalg.norm(move-shift*axis))
    gap=corridor(pc,actual,start)
    next_goal=goal-actual
    log.update(measured_end=actual.tolist(),shift_mm=mm(shift),drift_mm=mm(drift),high_return_clearance_mm=mm(gap),relative_high_target=next_goal.tolist())
    require(drift<.020 and abs(shift-dist)<.035 and shift>.035,'Base displacement unverified')
    require(gap>=0 and corridor(pc,start,high)>=0,'Measured return path obstructed')
    require(np.linalg.norm(next_goal)<.32,'Mobile return outside workspace')

def move(servo,obs,c,coords,log):
    from translate import translate
    arm='right'
    env=servo.env
    high=env.proprio()[arm].xyz.copy()
    route=path(obs,coords,high,log)
    if route is None:return
    pc,start,end,axis,dist=route
    def vertical(target,label):
        servo.move(arm,target,1.,c.yaw,label,limit=36,tolerance=.0025)
        if servo.done:return
        state=env.proprio()[arm]
        require(np.linalg.norm(state.xyz-target)<.005 and state.opening>.8,'Mobile tool uncertainty at '+label)
    vertical(start,'raise for retreat')
    if servo.done:return
    measured=env.proprio()[arm].xyz.copy()
    require(corridor(pc,measured,measured+(dist+log["overrun_reserve_mm"]*.001)*axis)>=0,'Measured departure obstructed')
    translate(servo,axis,dist,0,-1.,log)
    if servo.done:return
    actual=env.proprio()[arm].xyz.copy()
    update(pc,high,measured,end,axis,dist,actual,coords[0],log)
    if "side_axis"in log:
        away=np.asarray(log['side_axis']);ds=log['side_m']
        checks=side_check(pc,actual,away,measured)
        log['side_checks_mm']=mm(checks)
        require(min(checks)>=0,'Side departure obstructed')
        supplemental={}
        log['side_move']=supplemental
        translate(servo,away,ds,1,log['side_sign'],supplemental)
        if servo.done:return
        after=env.proprio()[arm].xyz.copy()
        shift=float((after-actual)@away)
        drift=float(np.linalg.norm(after-actual-shift*away))
        clearance=min(corridor(pc,after,measured),corridor(pc,after,start))
        supplemental.update(shift_mm=mm(shift),drift_mm=mm(drift),clearance_mm=mm(clearance),measured_end=after.tolist())
        require(shift>.035 and abs(shift-ds)<.035 and drift<.020,'Unverified side displacement')
        require(clearance>=0 and np.linalg.norm(coords[0]-after)<.32,'Measured side return unsafe')
    # The first calibrated frame was already in world coordinates. Recompute the
    # remaining vector from actual hand position, never apply a second base offset.
    vertical(start,'return above contact')
    if servo.done:return
    vertical(high,'resume after retreat')
    if servo.done:return
    log.update(status='verified',measured_return=env.proprio()[arm].xyz.copy().tolist())
