"""Transfer a pair of handled moka pots to one visible hotplate."""
import re
import numpy as np
import cv2
from airdive.planner import PlanningError
from airdive_v3 import compound
from airdive_v3.fixtures import _scene

def matches(text):
    if not isinstance(text,str):return False
    words=set(re.findall(r"[a-z]+",text.lower()))
    return (bool(words&{"both","two"}) and {"moka","stove"}<=words and
            bool(words&{"pot","pots"}) and bool(words&{"on","onto","atop"}) and bool(words&{"put","move","place","position","set","transfer","bring"}) and
            not re.search(r"n['’]t\b",text.lower()) and
            not words&{"not","never","except","without","avoid","instead","off","turn","switch","three","one","or",
                       "from","remove","beside","near","behind","under","next","and","then","only","either","nor"})

def burner(obs):
    xyz,(r,g,b)=_scene(obs)
    x,y,z=xyz.transpose(2,0,1)
    valid=np.isfinite(xyz).all(-1)&(np.abs(x)<.42)&(np.abs(y)<.43)&(z>.012)&(z<.054)
    red=valid&(r>1.38*np.maximum(g,b))&(r>80)
    n,labels,stats,_=cv2.connectedComponentsWithStats(cv2.dilate(np.uint8(red),np.ones((5,5),np.uint8)))
    proposals=[]
    for k in range(1,n):
        if stats[k,-1]<85:continue
        ring=xyz[red&(labels==k)]
        if len(ring)<60:continue
        lo,hi=np.quantile(ring,[.01,.99],axis=0)
        if np.any(hi[:2]-lo[:2]<.078) or np.any(hi[:2]-lo[:2]>.158):continue
        center=(lo[:2]+hi[:2])/2
        near=valid&((x-center[0])**2+(y-center[1])**2<.076**2)
        cloud=xyz[near]
        if len(cloud)<160:continue
        support=np.quantile(cloud[:,2],.90)
        cap=cloud[np.abs(cloud[:,2]-support)<.0016,:2]
        if len(cap)<90:continue
        p,q=np.quantile(cap,[.01,.99],axis=0)
        width=q-p
        if min(width)<.083 or max(width)>.15 or min(width)<max(width)*.76:continue
        xy=(p+q)*.5
        if np.linalg.norm(xy-center)>.021:continue
        angle=np.arctan2(cap[:,0]-xy[0],cap[:,1]-xy[1])
        if len(np.unique(np.floor(angle*4/np.pi)))<7:continue
        proposals.append((xy,support,float(width.mean()/2)))
    return proposals

def vessels(obs):
    out=[]
    for obj in compound._parts(obs,.065,.19):
        if np.any(np.abs(obj.xy)>.42) or not (.11<obj.h<.185 and .007<obj.size[0] and obj.size[1]<.028):continue
        rel=obj.points[:,:2]-obj.xy
        if len(rel)<200:continue
        distances=np.linalg.norm(rel,axis=1)
        span=float(np.quantile(distances,.995))
        if not .064<span<.115:continue
        tip=rel[distances>span*.9]
        if len(tip)<7:continue
        v=np.mean(tip,axis=0)
        if np.linalg.norm(v)<.8*span:continue
        direction=v/np.linalg.norm(v)
        perp=np.array([-direction[1],direction[0]])
        lateral=rel@perp
        axial=rel@direction
        low,high=np.quantile(lateral,[.01,.99])
        if not (.047<high-low<.098 and .35*span<-np.min(axial)<.9*span):continue
        if np.max(abs(lateral[axial>span*.8]))>.023:continue
        grip=obj.xy+direction*span*.755
        out.append(dict(center=obj.xy,grip=grip,heading=direction,h=obj.h,radius=.5*(high-low)))
    return out

def plan(obs):
    camera=obs.camera
    if (camera.depth.ndim!=2 or camera.rgb.shape!=camera.depth.shape+(3,)
            or camera.K.shape!=(3,3) or camera.T.shape!=(4,4)
            or not np.isfinite(camera.K).all() or not np.isfinite(camera.T).all()
            or np.min(np.diag(camera.K)[:2])<=0 or not np.isfinite(obs.table_z)):
        return [],'invalid camera geometry'
    pots=vessels(obs)
    plates=burner(obs)
    if len(pots)!=2 or len(plates)!=1:return [],'requires two distinct handled vessels and one burner'
    xy,z,r=plates[0]
    if np.linalg.norm(pots[0]['center']-pots[1]['center'])<.105:return [],'vessels touching'
    if min(np.linalg.norm(p['center']-xy)for p in pots)<.118:return [],'burner occupied'
    heading=pots[0]['heading']+pots[1]['heading']
    if np.linalg.norm(heading)<1.65:return [],'inconsistent handles'
    lane=np.array([heading[1],-heading[0]])/np.linalg.norm(heading)
    spacing=max(p['radius']for p in pots)+.011
    if not spacing<r*.9:return [],'insufficient separation'
    pots.sort(key=lambda p:np.linalg.norm(p['center']-xy))
    for p,side in zip(pots,[1,-1]):
        # The tool closes transverse to the lifted arch. Opposite yaw
        # directions are physically equivalent for the symmetric gripper.
        p.update(dest=xy+lane*spacing*side,stove=z,
                 yaw=float(np.arctan2(-p['heading'][0],p['heading'][1])%np.pi))
        p['yaw']=(p['yaw']+np.pi/2)%np.pi-np.pi/2
        p['yaw']+=np.pi/2
    return pots,None

def handle(obs,servo,text,events):
    if not matches(text) or servo.done:return False
    try:
        pots,reason=plan(obs)
    except (np.linalg.LinAlgError,PlanningError,cv2.error):
        pots,reason=[],'insufficient usable RGB-D evidence'

    if reason:
        events.append(dict(phase='reject pots',reason=reason))
        return False
    events.append(dict(phase='paired pots',plan=[{k:(v.tolist() if isinstance(v,np.ndarray)else float(v)) for k,v in p.items()} for p in pots]))
    for i,p in enumerate(pots):
        delta=p['grip']-p['center']
        height=obs.table_z+p['h']*.68
        if servo.done:break
        ok=compound._carry(servo,p['grip'],height,p['yaw'],p['dest']+delta,height+.22,height+p['stove']+.01,retreat=delta)
        events.append(dict(phase='pot transfer',index=i,completed=bool(ok)))
        if not ok:break
    return True
