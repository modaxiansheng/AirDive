import prepare
"""Open a supported hinged panel. Inputs are the same visual and proprioceptive signals as the base controller."""
from time import perf_counter
import os
import numpy as np
import door,metric
from airdive.planner import PlanningError

def need(x,msg):
    if not x:raise PlanningError(msg)

def locate(frame,source):
    need(source is not None,'no model handle')
    bar=door.locate(frame.camera.rgb)
    need(bar is not None,'missing or ambiguous handle ridge')
    h,w=frame.camera.rgb.shape[:2]
    a,b,c,d=np.asarray(source,dtype=float)*np.array([w,h,w,h])*.001
    need(0<=a<c<=w and 0<=b<d<=h and (c-a)*(d-b)<w*h*.24 and
         a-3<=bar.x<=c+3 and b-3<=bar.y<=d+3,'handle and prompt disagree')
    try:return metric.perception(frame.instruction,frame.camera,frame.table_z)
    except metric.Abstain as e:raise PlanningError(str(e))from e

def plan(frame,hand,panel,geometry):
    from reach620 import Target
    start=frame.arms[hand].xyz
    other=frame.arms['right' if hand=='left'else'left'].xyz
    follow=metric.arc(panel)
    _,aim,direction=follow[0]
    n=max(1,int(np.ceil(np.linalg.norm(aim-start)/.130)))
    approach=[('ready',start+(aim-start)*i/n,direction)for i in range(1,n)]
    path=approach+follow
    margins=[]
    for phase,p,az in path:
        if np.linalg.norm(p-other)<.120:return None
        if max(np.linalg.norm(p-start),np.linalg.norm(p-frame.arms[hand].xyz))>.59:return None
        r=geometry.verify(hand,Target(p,az),np.pi/2,az)
        if not (r and r['clear']):return None
        margins.append(float(min(r['margins'])))
    return path,min(margins)

def execute(frame,servo,detail,source):
    t0=perf_counter()
    selected,panel=locate(frame,source)
    if 'RTROOT'not in os.environ:os.environ['RTROOT']=os.environ['ROBOTWIN_ROOT']
    import reach620
    geometry=prepare.geometry()
    solutions=[]
    for hand in (['left','right']if selected=='free'else[selected]):
        trial=plan(frame,hand,panel,geometry)
        if trial:solutions.append((*trial,hand))
    detail.update(handle=panel.grip.tolist(),hinge=panel.hinge.tolist(),radius_m=panel.radius,
                  relief_m=panel.relief,span_m=panel.axis_width,valid_samples=panel.samples,
                  available=[p[2]for p in solutions],preview_ms=(perf_counter()-t0)*1000)
    need(solutions,'no arm with complete reach')
    path,margin,hand=max(solutions,key=lambda x:x[1])
    detail.update(arm=hand,minimum_ik_margin=margin,target_steps=len(path),apertures=[])
    def move(phase,goal,direction,aperture,dwell=1):
        servo.lean[hand]=(np.pi/2,direction)
        servo.move(hand,goal,aperture,direction,phase,dwell=dwell,tolerance=.005)
        state=servo.env.proprio()[hand]
        detail['apertures'].append([phase,float(state.opening)])
        if not servo.done:
            need(np.linalg.norm(state.xyz-goal)<.012,'handle trajectory deviated')
            if aperture==0:need(.025<state.opening<.95,'unverified gripper contact')
    for stage,pt,direction in path:
        if servo.done:break
        move(stage,pt,direction,0. if stage=='pull'else 1.)
        if stage=='touch'and not servo.done:move('grasp',pt,direction,0.,3)
    if not servo.done:move('release',pt,direction,1.,2)
    return detail
