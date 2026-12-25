"""Recover the head relative to a measured grasp. All clouds are RGB-D observations."""
from dataclasses import dataclass,replace
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from shape import require, Refuse


def direction(tool,block):
    # Rotate about the grip so the tool is on the receiving side and the camera
    # can see it past the two pads. The axis always points toward the head.
    x=block.face[0]-tool.grasp[0]
    require(abs(x)>.06,'no lateral observation corridor')
    sign=1 if x>0 else -1
    error=np.arctan2(np.sin(tool.yaw),np.cos(tool.yaw))
    return float((np.arctan2(.33,.94*sign)-error+np.pi)%(2*np.pi)-np.pi)


def rotate(t,yaw,pitch):
    # Positive pitch raises the working end.
    return (Rotation.from_rotvec([0.,0.,yaw])*
            Rotation.from_rotvec(np.array([*t.axis[::-1],0.])*[1.,-1.,0.]*pitch)).as_matrix()


def rectangle(t,H,W):
    x0,y0,x1,y1=np.asarray(t.box)*[W,H,W,H]/1000
    # Same source image, uncensored context around a unique geometric proposal.
    unit=max(1,min(W//8,H//6,int(np.ceil(max((x1-x0)*1.7/8,(y1-y0)*1.62/6)))))
    w,h=8*unit,6*unit
    left=int(np.clip(round((x0+x1-w)*.5),0,W-w))
    top=int(np.clip(round((y0+y1-h)*.5),0,H-h))
    require(left<=x0<x1<=left+w and top<=y0<y1<=top+h,'tool crop truncates the support')
    return left,top,left+w,top+h


def restore(box,window,h,w):
    if box is None:return
    x,y,u,v=window
    return (np.array(box)*[u-x,v-y,u-x,v-y]/[w,h,w,h]+np.array([x,y,x,y])*1000/[w,h,w,h]).tolist()


def closure(samples,grip,width):
    # Keep the same acceptance interval, permit two additional stationary holds.
    require(1<=len(samples)<=5 and np.isfinite(grip).all(),'invalid closure')
    for point,aperture in samples:
        require(np.isfinite(point).all() and .025<=aperture<=1 and
                np.linalg.norm(np.asarray(point)-grip)<=.006,'open circuit or displaced hand')
    delta=abs(samples[-1][1]-samples[-2][1]) if len(samples)>1 else np.inf
    if len(samples)<3 or delta>.025:
        require(len(samples)<5,'fingers have not settled')
        return False
    require(.45*width/.09<samples[-1][1]<1.8*width/.09,'settled opening inconsistent with shaft')
    return True


def safe_arc(p,t,b,origin,end,theta0,theta1,table,raising=False):
    # Check modelled sweep against other elevated surfaces. Floor reference,
    # moving tool and the actual impact patch are excluded by measured masks.
    free=np.isfinite(p).all(2)&(p[...,2]>table+.008)&~(t.silhouette|b.silhouette)
    other=p[free];depth=abs(t.heel[2]-t.grasp[2])
    count=max(4,int(np.ceil(np.linalg.norm(end-origin)/.015)),int(abs(theta1-theta0)/.12))
    for u in np.linspace(0.,1.,count):
        hand=origin+(end-origin)*u
        theta=theta0+u*(theta1-theta0)
        head=hand+rotate(t,theta,0)@(t.heel-t.grasp)
        axis=np.array([np.cos(theta+t.yaw),np.sin(theta+t.yaw)])
        norm=np.array([axis[1],-axis[0]])
        d=other-hand
        danger=(abs(d[:,:2]@axis)<.027)&(abs(d[:,:2]@norm)<.037)&(d[:,2]>-.016)
        require(not danger.any(),'wrist path obstructed')
        sole=(np.linalg.norm(other[:,:2]-head[:2],axis=1)<t.radius+.012)&(other[:,2]>head[2]-.009)
        require(not sole.any(),'head path obstructed')
        tool=(abs(d[:,:2]@norm)<.022)&(abs(d[:,:2]@axis)<.074)&(d[:,2]>-depth-.006)
        require(not tool.any(),'handle path obstructed')
        if raising:
            require(hand[2]-table>.128,'not high enough to pivot')


def geometry(p,t,b,table,arms,hint):
    from shape import path
    arm,wps=path(p,table,t,b,arms,hint)
    theta=direction(t,b)
    require(.5<abs(theta)<1.65,'unsupported side turn')
    raised=wps['lift'].copy();raised[2]=max(raised[2],table+.168)
    require(raised[2]<table+.21,'high approach unavailable')
    # Approach clearance and grasp geometry are shared with the prior routine.
    safe_arc(p,t,b,raised,raised,0,theta,table,True)
    hover=b.face-rotate(t,theta,0)@(t.heel-t.grasp)+[0,0,.036]
    far=hover.copy();far[2]=raised[2]
    require(np.linalg.norm(hover-arms[arm])<.5,'target outside local reach')
    safe_arc(p,t,b,raised,far,theta,theta,table)
    safe_arc(p,t,b,far,hover-[0.,0.,.036],theta,theta,table)
    return arm,raised,theta


@dataclass
class Fit:
    heel: np.ndarray
    pitch: float
    yaw: float
    support: list
    median: float
    def pack(self):
        return dict(heel=self.heel.tolist(),pitch=self.pitch,yaw=self.yaw,
                    support=self.support,median=self.median)


def refit(p,t,hand,theta,above,debug):
    """Find a 3D rigid transform from observed collar, claw and handle evidence.
    Search is relative to the closed jaws. Never assign a pose from commanded yaw alone.
    """
    keep=np.isfinite(p).all(axis=2)&(p[:,:,2]>above+.009)
    pts=p[keep]-hand
    pts=pts[np.linalg.norm(pts,axis=1)<.148]
    front=np.array([np.cos(t.yaw+theta),np.sin(t.yaw+theta)])
    across=np.array([-front[1],front[0]])
    along=pts[:,:2]@front;side=pts[:,:2]@across
    take=(abs(side)<.036)&(abs(along)>.022)
    pts=pts[take];along=along[take]
    debug['visible']=[len(pts),int((along>.04).sum()),int((along<-.026).sum())]
    require(len(pts)>50 and (along>.04).sum()>=25,'head completely hidden')
    tree=cKDTree(pts)
    model=t.points-t.grasp
    coord=model[:,:2]@t.axis
    rings=t.shell-t.grasp
    claw=model[model[:,2]>model[:,2].max()-.018]
    rear=model[coord<np.min(coord)+.020]
    shaft=model[(coord>.021)&(coord<.053)]
    require(min(map(len,(rear,rings,claw,shaft)))>=9,'no distinct surface templates')
    groups=[rings,claw,rear,shaft]
    N=np.array([-t.axis[1],t.axis[0],0.])
    def sym(a):return np.concatenate((a,a-2*(a@N)[:,None]*N))
    samples=[sym(q[::max(1,len(q)//22)]) for q in groups]
    model=np.vstack(samples)
    cuts=np.cumsum([len(q) for q in samples])[:-1]
    def evaluate(phi,tilt,shift):
        R=rotate(t,phi,tilt)
        Q=model@R.T+shift
        d,ii=tree.query(Q,distance_upper_bound=.019)
        I=np.split(d,cuts)
        score=float(np.mean([np.mean(np.minimum(v,.016)) for v in I]))
        return score,d,ii,Q,R
    rank=[]
    for tilt in np.arange(-1.04,1.06,.08):
        for phi in theta+np.arange(-.18,.19,.09):
            loss,*_=evaluate(phi,tilt,np.zeros(3))
            rank.append((loss,phi,tilt))
    loss,phi,tilt=min(rank)
    shift=np.zeros(3)
    for step in (.052,.03,.016,.008):
        loss,phi,tilt=min((evaluate(a,b,shift)[0],a,b)for a in phi+np.array([-step,0.,step])for b in tilt+np.array([-step,0.,step]))
        _,d,ii,Q,R=evaluate(phi,tilt,shift)
        valid=np.where(d<.013)[0]
        require(len(valid)>19,'no local cross-view support')
        shift+=np.clip(np.median(pts[ii[valid]]-Q[valid],axis=0),-.002,.002)
    loss,d,ii,Q,R=evaluate(phi,tilt,shift)
    # Count distinct observed depth points, never repeated matches to one ray.
    supports=[len(np.unique(x[y<.008]))for x,y in zip(np.split(ii,cuts),np.split(d,cuts))]
    median=float(np.median(d[np.isfinite(d)]))
    foot=hand+R@(t.heel-t.grasp)+shift
    fit=Fit(foot,float(tilt),float(phi),supports,median)
    debug.update(fit.pack(),loss=loss,translation=shift.tolist())
    require(abs(phi-theta)<.23 and np.linalg.norm(shift)<.012,'unsupported pose drift')
    require(supports[0]>=3 and supports[1]>=8 and supports[2]>=8 and supports[3]>=7,
            'insufficient independent collar, claw, butt or shaft support')
    require(loss<.0085 and median<.007,'residual too large')
    require(foot[2]>above+.015,'working face too low')
    return fit
