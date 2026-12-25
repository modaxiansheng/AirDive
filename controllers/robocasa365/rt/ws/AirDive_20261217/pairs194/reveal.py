"""A bounded open-hand view change, enabled only after an initial geometric refusal."""
from dataclasses import replace
from types import SimpleNamespace
import math
import numpy as np
import cv2
import primary
from airdive.geometry import crop
from airdive.planner import PlanningError
from policy import check_proposal
from selection import side_for
from scripts import fixture_routes as geom
from primary import need

BEFORE=primary.execute
ELIGIBLE=('ambiguous or absent horizontal bar','partial, near center or clipped bar')

def pixel_box(plan,shape):
    check_proposal(plan)
    h,w=shape
    x,y,r,b=np.rint(np.array(plan.source)*np.array([w,h,w,h])/1000).astype(int)
    need(0<=x<r<=w and 0<=y<b<=h and (r-x)*(b-y)<.25*w*h,'invalid local proposal')
    m=np.zeros(shape,dtype=bool)
    m[y:b,x:r]=True
    return m

def grid(cam,points):
    p=(points-cam.T[:3,3])@cam.T[:3,:3]
    need(np.isfinite(p).all()and np.min(p[:,2])>.1,'bad projected input')
    q=p@cam.K.T
    x,y=np.rint(q[:,:2]/q[:,2:]).astype(int).T
    ok=(x>=0)&(x<cam.depth.shape[1])&(y>=0)&(y<cam.depth.shape[0])
    return x[ok],y[ok],p[ok,2]

def clear(points,valid,hand,goal):
    delta=goal-hand
    length=np.linalg.norm(delta)
    need(.1<length<.65,'view travel outside limit')
    t=np.clip(((points-hand)@delta)/(length**2),0.,1.)
    clearance=np.linalg.norm(points-hand-t[:,:,None]*delta,axis=2)
    beyond=valid&(np.linalg.norm(points-hand,axis=2)>.13)
    need(beyond.sum()>=250 and not np.any(beyond&(clearance<.09)),'obstacle near proposed view path')

def prepare(o,plan,log):
    primary.validate(o)
    hand=o.arms['right'].xyz
    need(o.arms['right'].opening>=.4,'hand closed')
    side=side_for(o.instruction)
    box=pixel_box(plan,o.camera.depth.shape)
    cloud,valid=crop(o.camera,(0,0,1000,1000))
    rel=cloud[:,:,2]-o.table_z
    below=valid&(rel>-.65)&(rel<-.055)
    n,t,d,a,p=primary.panel(o,cloud,below,{})
    need(-.06<p<.22,'uncertain panel clearance')
    tangent=side*t
    # Ray fan across the upper fascia. Verify the visible near surface is connected.
    lateral=np.arange(.06,.76,.018)
    heights=np.arange(.065,.223,.015)
    uv=np.array(np.meshgrid(lateral,heights)).reshape(2,-1).T
    fan=hand+n*p+tangent*uv[:,0,None]
    fan[:,2]=o.table_z-uv[:,1]
    x,y,z=grid(o.camera,fan)
    close=valid&(d<-.09)&(d>-.72)&(rel>-.10)&(rel<.85)&(o.camera.depth<.90)
    _,labels,stats,_=cv2.connectedComponentsWithStats(close.astype('uint8'))
    under=close[y,x]&(z-o.camera.depth[y,x]>.12)
    ids,cnt=np.unique(labels[y[under],x[under]],return_counts=True)
    need(len(ids)>0,'no coherent foreground over fascia')
    k=int(ids[np.argmax(cnt)])
    front=labels==k
    count=int(np.sum(front[y,x]&under))
    panel=int(np.sum((abs(d[y,x]-p)<.012)&valid[y,x]))
    src=int((box&front).sum())
    same=int((box&valid&(a>.03)&(a<.85)&(abs(d-p)<.08)&(rel<-.035)&(rel>-.3)).sum())
    log.update(coverage=count,fan=len(x),panel=panel,blocker_pixels=int(stats[k,4]),
               proposal_on_foreground=src,proposal_on_panel=same)
    need(len(x)>=180 and count>=.15*len(x) and panel>=20 and stats[k,4]>=100,
         'insufficient occlusion or panel support')
    need(src>=16 or same>=8,'no model evidence on the occluder or requested panel')
    # Move away from that side, over the visible counter, without approaching its front.
    counter=valid&(a<-.025)&(a>-.80)&(abs(rel)<.008)&(abs(d-p)<.20)
    need(counter.sum()>=200,'missing opposite support')
    span=-float(np.quantile(a[counter],.05))
    shift=min(.43,.75*span)
    need(shift>=.28,'insufficient observed room')
    patch=counter&(abs(a+shift)<.065)
    need(patch.sum()>=38 and np.ptp(d[patch])>.045,'missing lateral surface')
    goal=hand-shift*tangent+min(0.,p-.10)*n
    goal[2]=o.table_z+.16
    need(hand[2]-o.table_z>=.20 and goal[2]-o.table_z>.15 and
         goal[2]<=hand[2] and (goal-hand)@n<.001,'unsafe observation position')
    clear(cloud,valid,hand,goal)
    log.update(shift_m=shift,deck_pixels=int(patch.sum()),target=goal.tolist(),panel_m=float(p))
    return goal,n,front,box

def checked(o,new,plan,n,front,box,log):
    need(o.instruction==new.instruction and new.table_z==o.table_z and new.arms['right'].opening>=.8,
         'unexpected sensor or closed hand')
    need(np.allclose(o.camera.K,new.camera.K,rtol=0,atol=1e-8)and
         np.linalg.norm(new.camera.T[:3,3]-o.camera.T[:3,3])<.02 and
         np.linalg.norm(new.camera.T[:3,:3]-o.camera.T[:3,:3])<.06,'unexpected camera displacement')
    # The original right-hand reset anchor defines the side, never the moving hand.
    evidence=log['fresh']={}
    current=replace(o,camera=new.camera)
    rail,m=primary.inspect(current,evidence)
    need('evidence'not in evidence and evidence['visible']>=30,'fresh support still partial')
    need(rail.inward@n>.995,'inconsistent front normal')
    points,valid=crop(new.camera,(0,0,1000,1000))
    x,y,z=grid(o.camera,points[m&valid])
    need(len(x)>=.9*m.sum(),'incomplete geometric registration')
    reveal=front[y,x]&(z-o.camera.depth[y,x]>.12)
    count=len(np.unique(np.c_[x[reveal],y[reveal]],axis=0))
    direct=int(box[y,x].sum())
    log.update(previously_blocked=count,direct_pixels=direct,registered=len(x))
    need(count>=8 and 2*count>=len(x),'new region not previously occluded')
    need((direct>=8 and 2*direct>=len(x))or
         (plan.action=='press' and (box&front).sum()>=16 and 3*count>=2*len(x)),
         'proposal not linked to newly visible region')
    start=rail.point-.12*rail.inward+.26*geom.UP
    hand=new.arms['right'].xyz
    need(np.linalg.norm(start-hand)<.94 and min(hand[2],start[2])>o.table_z+.08,'unsafe return to approach')
    # Require observed clearance for the high approach, even after moving.
    delta=start-hand
    need(np.linalg.norm(delta)>.03,'uncertain approach')
    along=np.clip((points-hand)@delta/(delta@delta),0.,1.)
    near=np.linalg.norm(points-hand-along[:,:,None]*delta,axis=2)
    need(not (valid&(np.linalg.norm(points-hand,axis=2)>.13)&(near<.075)).any(),'approach obstacle')
    return rail

def execute(servo,o,pending,detail):
    try:
        return BEFORE(servo,o,pending,detail)
    except PlanningError as original:
        if str(original)not in ELIGIBLE or detail['approved']or servo.env.steps or servo.log or servo.done:
            raise
        try:plan=pending.result()
        except PlanningError:raise original
        witness=detail['recovery']=dict(original=str(original),admitted=False,contact=False)
        try:
            goal,n,front,box=prepare(o,plan,witness)
        except PlanningError as reject:
            witness['declined']=str(reject)
            raise original
        witness['admitted']=True
        yaw=math.atan2(n[1],n[0])
        try:
            geom.move(servo,SimpleNamespace(inward=n,yaw=yaw),goal,1.,'uncover',72,0.)
        finally:
            if servo.env.steps:
                view=servo.env.observe()
                witness['observed_step']=servo.env.steps
        if servo.done:return
        hand=servo.env.proprio()['right']
        need(np.linalg.norm(hand.xyz-goal)<=.011 and hand.opening>=.8,'view move missed')
        rail=checked(o,view,plan,n,front,box,witness)
        witness['contact']=True
        geom.preapproach(servo,rail)
        if not servo.done:
            need(servo.env.proprio()['right'].opening>=.8,'hand not open after prealignment')
            geom.pull_drawer(servo,rail,approached=True)
