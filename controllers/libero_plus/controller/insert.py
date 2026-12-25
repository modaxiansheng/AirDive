"""Locate an open side-facing cabinet using only the main RGB-D view."""
import numpy as np
from airdive_v3 import fixtures,compound
from airdive.planner import PlanningError

def fit(obs):
    xyz,rgb=fixtures._scene(obs)
    z=xyz[...,2]
    band=(z>.18)&(z<.26)&np.isfinite(z)
    if band.sum()<500:return
    bins,cnt=np.unique(np.rint(z[band]/.004),return_counts=True)
    height=bins[cnt.argmax()]*.004
    flat=band&(abs(z-height)<.0045)
    patches=[p for p,m,d in fixtures._parts(xyz,flat,140) if np.max(d[:2])>.14]
    if not patches:return
    cloud=np.concatenate(patches)
    # A broad roof persists across a depth interval. The thin leaf can touch the roof.
    ix=np.rint(cloud[:,1]/.008).astype(int)
    keys,counts=np.unique(ix,return_counts=True)
    core=keys[counts>=max(40,.35*counts.max())]
    if len(core)<8:return
    dense=cloud[np.isin(ix,core)]
    xmin,xmax=np.quantile(dense[:,0],[.01,.99])
    span=xmax-xmin
    if not .26<span<.43:return
    centre=(xmin+xmax)*.5
    base=cloud[(cloud[:,0]>xmin+.45*span)&(cloud[:,0]<xmax-.012)]
    if len(base)<220:return
    front=float(np.quantile(base[:,1],.006))
    side=cloud[(cloud[:,1]<front-.025)&(cloud[:,1]>front-span)&(abs(cloud[:,0]-xmin)<.52*span)]
    if len(side)<75:return
    x,y=side[:,0],side[:,1]
    slope,offset=np.polyfit(y,x,1)
    width=np.quantile(abs(x-y*slope-offset),.96)
    near=np.quantile(y,.01)
    if abs(slope)>.62 or width>.017 or not .45*span<front-near<.83*span:return
    hinge_y=front+.06*span
    hinge=np.r_[slope*hinge_y+offset,hinge_y]
    end=np.r_[slope*near+offset,near]
    if abs(hinge[0]-xmin)>.15*span:return
    return dict(height=height,front=front,centre=centre,span=span,hinge=hinge.tolist(),edge=end.tolist(),width=width)

def handle(obs,servo,text,events):
    if not all(s in text for s in ('yellow','mug','microwave','close')):return False
    rims=compound._rims(obs)
    if not rims:return False
    mug=max(rims,key=compound._yellow)
    if compound._yellow(mug)<18:return False
    shape=fit(obs)
    if shape is None:return False
    events.append(shape)
    hinge=np.asarray(shape['hinge']); end=np.asarray(shape['edge'])
    z=obs.table_z
    handle=mug.points[:,1].min()
    if mug.xy[1]-handle<mug.size[1]/2+.012:return False
    grasp=np.r_[mug.xy[0],handle+.01,z+.059]
    # Keep hand and wrist clear of the near tip of the door.
    front=shape['front']
    center=shape['centre']-.045*shape['span']
    insertion=np.r_[center,front+.025,grasp[2]+.052]
    def move(xyz,opening,phase,pitch=1.25,dwell=0):
        if not servo.done:
            push=phase=="push door"
            servo.move("right",xyz,opening,np.pi/2,phase,pitch=pitch,dwell=dwell,
               tolerance=.03 if push else .006,limit=10 if push else 36)
    move(grasp+[0.,-.06,.11],1.,"approach",dwell=14)
    move(grasp+[0.,-.035,0.],1.,"lower")
    move(grasp,1.,"straddle")
    move(grasp,0.,"grasp",dwell=10)
    drift=servo.env.proprio()['right'].xyz.copy()-grasp
    dz=float(np.clip(drift[2],0,.022)) if drift[2]>.008 else 0.
    events.append(dict(grasp_height_error=float(drift[2]),lift_correction=dz))
    insertion[2]+=dz
    move(grasp+[0.,0.,.052+dz],0.,"lift")
    if servo.done or servo.env.proprio()["right"].opening<.018:return True
    move(insertion-[0.,.15,0.],0.,"align")
    move(insertion,0.,"insert")
    move(insertion-[0.,0.,.012],1.,"release",dwell=9)
    move(insertion-[0.,.18,0.],1.,"withdraw")
    move(insertion+[0.,-.18,.18],0.,"lift",pitch=.4)
    axis=end-hinge
    radius=np.linalg.norm(axis)*.75
    angle=np.arctan2(axis[1],axis[0])
    for i,a in enumerate(np.linspace(angle-.35,.01,13)):
        xy=hinge+radius*np.array([np.cos(a),np.sin(a)])
        if not i:move(np.r_[xy,z+shape['height']+.08],0.,"above door",pitch=0.)
        move(np.r_[xy,z+.168],0.,"push door",pitch=0.)
    return True

