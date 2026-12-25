"""Side-opening handle: metric face plane, independent relief and swept-endpoint preview.
No network, environment, task key, state, target annotations, or actuation.
"""
import math
import numpy as np
import cv2
import door
from dataclasses import dataclass

class Abstain(ValueError):pass
def require(flag,msg):
    if not flag:raise Abstain(msg)

@dataclass
class Aperture:
    grip:np.ndarray
    hinge:np.ndarray
    normal:np.ndarray
    radius:float
    relief:float
    samples:int
    axis_width:float

def perception(instruction,cam,table):
    arm=door.language(instruction)
    require(arm is not None,'unsupported instruction')
    bar=door.locate(cam.rgb)
    require(bar,'ambiguous or absent ridge')
    require(cam.depth is not None and cam.depth.shape==cam.rgb.shape[:2],'no aligned depth')
    require(np.isfinite(table) and np.isfinite(cam.K).all() and np.isfinite(cam.T).all(),'missing calibration')
    require(cam.K.shape==(3,3) and cam.T.shape==(4,4) and np.linalg.det(cam.K)>0 and
        abs(np.linalg.det(cam.T[:3,:3])-1)<1e-3,'invalid calibration')
    v,u=np.indices(cam.depth.shape)
    rays=np.stack([u,v,np.ones_like(u)],axis=2)@(cam.T[:3,:3]@np.linalg.inv(cam.K)).T
    depth=np.asarray(cam.depth,float)
    ok=np.isfinite(depth)&(depth>.05)&(depth<2.)
    xyz=np.where(ok,depth,0.)[:,:,None]*rays+cam.T[:3,3]
    height=xyz[:,:,2]-table
    ok&=(height>.009)&(height<.40)
    x,y=bar.x,bar.y
    w=bar.right-bar.left
    patch=(abs(v-y)<.114*w)&(u>x-.54*w)&(u<x-.09*w)
    require((patch&ok).sum()>.68*patch.sum(),'insufficient facade')
    # Vertical facade, robust paired slopes across the face. Require front-on camera.
    X,Y,Z=xyz[ok&patch].T
    require(np.ptp(X)>.050,'narrow facade')
    mask=np.ones_like(X,bool)
    for _ in range(3):
        a,b=np.linalg.lstsq(np.stack((X[mask],np.ones(mask.sum())),axis=-1),Y[mask],rcond=None)[0]
        mask=np.abs(a*X+b-Y)<.005
        require(mask.mean()>=.68,'nonplanar facade')
    n=np.array([-a,1.,0.]);n/=np.linalg.norm(n)
    t=np.array([n[1],-n[0],0.])
    require(n[1]>.90 and (cam.T[:3,3]@n-b*n[1])<-.25,'unsupported face angle')
    relief=b*n[1]-xyz@n
    # Metric foreground must be a single elongated upright component.
    region=ok&(np.abs(u-x)<=.095*w)&(relief>.009)&(relief<.065)
    count,idx,stats,_=cv2.connectedComponentsWithStats(region.astype('uint8'),8)
    eligible=[]
    for k in range(1,count):
        if stats[k,-1]<20:continue
        cloud=xyz[idx==k]
        if np.ptp(cloud[:,2])<.050 or abs(np.median(v[idx==k])-y)>.13*w:continue
        if np.ptp(cloud@t)>.043:continue
        eligible.append((k,cloud))
    require(len(eligible)==1,'missing or ambiguous foreground')
    k,bar3=eligible[0]
    bx=bar3@t
    near=np.abs(relief[idx==k]-np.median(relief[idx==k]))<.007
    require(near.mean()>.70 and np.ptp(bar3[near,2])>.045,'irregular handle')
    require(abs(np.median(u[idx==k])-x)<max(4,bar.width+1),'RGB-D mismatch')
    span=np.ptp(bx[near]);require(.003<span<.030,'handle width')
    z=np.median(bar3[near,2])
    offset=np.median(relief[idx==k][near])
    require(offset>=.014,'insufficient pad standoff')
    # Infer grip slightly behind the visible front surface, keeping finger ends off glass.
    grip=(b*n[1]-offset+min(.004,offset-.013))*n+np.median(bx[near])*t+np.array([0.,0.,z])
    # Hinge at left edge of observed support. Find first gap in contiguous metric
    # occupancy rather than treating a partial RGB edge as the hinge.
    valid=ok&(abs(relief)<.007)&(np.abs(xyz[:,:,2]-z)<.036)
    q=(grip-xyz[valid])@t
    bins=np.arange(.026,.35,.004);hist=np.histogram(q,bins=bins)[0]
    gaps=np.where(np.convolve((hist<2).astype(int),np.ones(3,int),mode='valid')==3)[0]
    require(len(gaps)>0,'no visible hinge edge')
    radius=float(bins[gaps[0]])
    require(.100<radius<.315,'unsupported hinge radius')
    hinge=grip-radius*t+(b*n[1]-grip@n)*n
    # Check visible swept region above support, excluding only observed bar pixels
    # and facade. This does not certify occluded space or continuous IK.
    obs=xyz[ok&(idx!=k)&(relief>.011)&(height>.021)&(xyz[:,:,2]<z+.095)]
    along=(obs-hinge)@t
    front=(hinge-obs)@n
    blockers=(along>-.012)&(np.hypot(along,front)<radius+.034)
    require(not np.any(blockers),'observed sweep obstruction')
    return arm,Aperture(grip,hinge,n,radius,float(offset),len(bar3),float(span))

def arc(aperture):
    g,h,n=aperture.grip,aperture.hinge,aperture.normal
    az=math.atan2(n[1],n[0])
    steps=[('approach',g-.064*n,az),('touch',g,az)]
    for phi in np.linspace(0.,-math.pi/2,13)[1:]:
        c,s=math.cos(phi),math.sin(phi)
        rot=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        steps.append(('pull',h+rot@(g-h),az+phi))
    return steps

def kinematic_preview(arm,aperture,geometry):
    from reach620 import Target
    result={}
    for hand in ([arm]if arm!='free'else['left','right']):
        path=arc(aperture)
        prefix=[]
        for phase,point,az in path:
            v=geometry.verify(hand,Target(point,az),np.pi/2,az)
            if not v or not v['clear']:break
            prefix.append(float(min(v['margins'])))
        result[hand]=dict(accepted_prefix=len(prefix),expected=len(path),complete=len(prefix)==len(path),
                        margin=min(prefix,default=None))
    return result
