"""Metric hammer and impact patches. Consumes the observation only. Distances in metres."""
import numpy as np,cv2
from dataclasses import dataclass

class Refuse(ValueError): pass
def require(x,why):
    if not x:raise Refuse(why)

@dataclass
class Tool:
    grasp: np.ndarray
    axis: np.ndarray
    heel: np.ndarray
    radius: float
    shell_error: float
    width: float
    shell: np.ndarray
    silhouette: np.ndarray
    points: np.ndarray
    box: tuple
    @property
    def yaw(self):return float(np.arctan2(self.axis[1],self.axis[0]))
@dataclass
class Target:
    face: np.ndarray
    radius: float
    height: float
    normal: np.ndarray
    silhouette: np.ndarray
    box: tuple

def components(p,table):
    h,w=p.shape[:2]; dz=p[...,2]-table
    fg=np.isfinite(p).all(axis=-1)&(dz>.004)&(dz<.33)
    n,l,stat,_=cv2.connectedComponentsWithStats(fg.astype(np.uint8))
    for ix,(x,y,a,b,count) in enumerate(stat[1:],1):
        if count<95 or min(x,y,w-x-a,h-y-b)<1:continue
        mask=l==ix
        pts=p[mask]
        yield mask,pts,tuple((np.array([x,y,x+a,y+b])*1000/[w,h,w,h]).tolist())

def block(pts,mask,box,table):
    top=float(np.quantile(pts[:,2],.98))
    height=top-table
    require(.025<height<.085,'block height')
    q=pts[pts[:,2]>=top-.0025]
    require(len(q)>85,'insufficient top')
    e,u=np.linalg.eigh(np.cov(q.T))
    require(e[0]<e[1]*.006 and abs(u[2,0])>.985,'tilted or broken top')
    xy,d,theta=cv2.minAreaRect(q[:,:2].astype(np.float32))
    require(.026<min(d) and max(d)<.087 and max(d)/min(d)<1.15,'not a square cap')
    require(.65<height/np.mean(d)<1.24,'not an isolated block')
    area=cv2.contourArea(cv2.convexHull(q[:,:2].astype('f')))
    require(area/(d[0]*d[1])>.88,'round or sparse target')
    whole=pts[:,:2]-xy
    require(np.quantile(np.linalg.norm(whole,axis=1),.996)<.77*max(d),'extended object')
    return Target(np.r_[xy,top],min(d)*.5,height,u[:,0],mask,box)
def hammer(pts,mask,box,table):
    xy=pts[:,:2]
    z=pts[:,2]-table
    ev,u=np.linalg.eigh(np.cov(xy.T))
    require(ev[1]>8*ev[0] and .06<z.max()<.16,'not an elongated hammer')
    axis=u[:,1]
    a=xy@axis;lo,hi=np.quantile(a,[.001,.999]);length=hi-lo
    require(.102<length<.31,'impossible handle')
    summit=z>np.quantile(z,.93)
    if np.median(a[summit])<.5*(lo+hi):axis=-axis
    for _ in range(2):
        a=xy@axis;lo,hi=np.quantile(a,[.001,.999]);length=hi-lo
        shaft=(a>lo+.12*length)&(a<lo+.58*length)
        require(shaft.sum()>75,'insufficient handle')
        ev,u=np.linalg.eigh(np.cov(xy[shaft].T))
        require(ev[1]>5*ev[0],'broken handle')
        axis=u[:,1]*np.sign(u[:,1]@axis)
    tangent=np.array([-axis[1],axis[0]])
    a=xy@axis;b=xy@tangent
    lo,hi=np.quantile(a,[.001,.999]);length=hi-lo
    s=(a-lo)/length
    grip=(s>.22)&(s<.49)
    bl,bh=np.quantile(b[grip],[.015,.985]);bc=(bl+bh)*.5
    width=bh-bl
    require(.011<width<.044,'grip width')
    require(np.median(s[summit])>.62 and np.quantile(z[summit],.8)>np.quantile(z[grip],.95)+.024,'no raised head')
    require(np.ptp(np.quantile(b[summit],[.01,.99]))>=width*.8,'narrow point')
    depth_axis=lo+.35*length
    cross=abs(a-depth_axis)<.011
    require(cross.sum()>22,'sparse grip section')
    grip_top=float(np.quantile(z[cross],.95))
    # Contacting a swept handle between its middle and lower surface.
    grip_z=grip_top-.70*width
    require(.019<grip_z<.075,'table clearance')
    grasp=np.r_[axis*depth_axis+tangent*bc,table+grip_z]
    # The face is down. Estimate a support circle constrained to the shaft axis,
    # using lateral curvature of the visible collar. Reject a weak arc or a fit
    # extrapolated beyond the observed zone. Report uncertainty, not a hidden normal.
    ring=(s>.76)&(z<.023)&(z>.004)
    require(ring.sum()>=9 and z[ring].min()<.011,'no foot near table')
    x=a[ring];y=b[ring]-bc
    require(np.ptp(x)>.008 and np.ptp(y)>.002,'support arc too short')
    midpoint=np.mean(x); q=x-midpoint
    center,rr=np.linalg.lstsq(np.c_[2*q,np.ones_like(q)],q*q+y*y,rcond=None)[0]
    rad=float(np.sqrt(rr+center**2));ax=float(midpoint+center)
    residual=float(np.quantile(np.abs(np.hypot(x-ax,y)-rad),.90))
    require(.006<rad<.022 and residual<.003 and x.min()<=ax<=x.max(),'uncertain shoe radius')
    require(np.ptp(np.unwrap(np.sort(np.arctan2(y,x-ax))))>.65,'insufficient support arc')
    heel=np.r_[axis*ax+tangent*bc,table]
    require(.062<np.linalg.norm(heel[:2]-grasp[:2])<.22,'head not separated from grip')
    return Tool(grasp,axis,heel,rad,residual,width,pts[ring],mask,pts,box)
def measure(p,table):
    tools=[];blocks=[]
    for mask,pts,box in components(p,table):
        for out,op in ((tools,hammer),(blocks,block)):
            try:out.append(op(pts,mask,box,table))
            except Refuse:pass
    require(len(tools)==1 and len(blocks)==1,'ambiguous tools=%d blocks=%d'%(len(tools),len(blocks)))
    t,b=tools[0],blocks[0]
    require(not (t.silhouette&b.silhouette).any(),'same object')
    return t,b
def path(p,table,t,b,arms,hint):
    dist={k:np.linalg.norm(np.asarray(v)[:2]-b.face[:2])for k,v in arms.items()}
    require(set(dist)=={'left','right'},'arm observations missing')
    arm=min(dist,key=dist.get) if hint is None else hint
    require(arm in arms and (hint is not None or abs(dist['left']-dist['right'])>.03),'arm ambiguous')
    start=np.array(arms[arm])[:3]
    impact=b.face+(t.grasp-t.heel)
    require(np.linalg.norm(start-t.grasp)<.5 and np.linalg.norm(impact-start)<.49,'outside reach')
    require(np.linalg.norm(t.heel[:2]-b.face[:2])>b.radius+t.radius+.025,'tool and block not separate')
    clearance=b.radius-t.radius-t.shell_error
    require(clearance>.009,'unsafe impact patch')
    depth=t.grasp[2]-table
    require(impact[2]>table+depth+.02 and np.linalg.norm(impact[:2]-b.face[:2])>b.radius+.045,'finger collision at impact')
    height=table+max(.149,b.height+depth+.057)
    require(height<table+.21 and height>t.points[:,2].max()+.024,'insufficient lift')
    above=t.grasp.copy();above[2]=height
    crossed=impact.copy();crossed[2]=height
    hover=impact+[0.,0.,.036]
    # Check the visible finger and tool corridors. No unobserved object states.
    valid=np.isfinite(p).all(axis=-1)&(p[...,2]>table+.008)
    other=p[valid&~t.silhouette]
    foreign=p[valid&~(t.silhouette|b.silhouette)]
    side=np.array([-t.axis[1],t.axis[0]])
    for src,dst in [(above,t.grasp),(above,crossed),(crossed,impact)]:
        for f in np.linspace(0.,1.,int(2+np.ceil(np.linalg.norm(src-dst)/.012))):
            tip=src+f*(dst-src)
            v=other-tip
            in_way=(np.abs(v[:,:2]@t.axis)<.021)&(np.abs(v[:,:2]@side)<.065)&(v[:,2]>-.012)
            require(not in_way.any(),'obstruction in gripper path')
            shift=tip-t.grasp
            w=foreign-(t.heel+shift)
            hit=(np.linalg.norm(w[:,:2],axis=1)<t.radius+.012)&(w[:,2]>-.009)
            require(not hit.any(),'obstruction ahead of hammer')
            q=foreign-tip
            near=(np.abs(q[:,:2]@side)<.024)&(np.abs(q[:,:2]@t.axis)<.075)&(q[:,2]>-.043)
            require(not near.any(),'obstruction under handle')
    return arm,dict(approach=above,lower=t.grasp,grasp=t.grasp,lift=above,transfer=crossed,hover=hover,impact=impact)

def confirm(p,t,wrist,expected,b):
    """Post-lift cross check. Look for the collar, claw and remote handle end,
    translated with the measured grip. Refuse projection beyond the block face."""
    pts=p[np.isfinite(p).all(axis=-1)]
    def evidence(pool,r):
        # The collar faces away from the head camera, so do not infer a normal by
        # fitting a plane to an occluded underside. Check predicted collar sides.
        center=np.mean(pool,axis=0)
        local=pts[np.linalg.norm(pts-center,axis=1)<.047]
        if not len(local):return 0
        ii=np.zeros(len(local),dtype=bool)
        for a in pool[::max(1,len(pool)//45)]:
            ii|=np.linalg.norm(local-a,axis=1)<r
        return int(ii.sum())
    delta=wrist-t.grasp
    toe=t.heel+delta
    require(toe[2]>b.face[2]+.017,'no hammer descent clearance')
    rel=t.points-t.heel
    back=rel[:,:2]@t.axis<-.121
    claw=rel[:,2]>rel[:,2].max()-.017
    require(back.sum()>15 and claw.sum()>15,'missing tool landmarks')
    counts=[evidence(t.shell+delta,.007),evidence(t.points[back]+delta,.008),evidence(t.points[claw]+delta,.008)]
    require(counts[0]>=3 and counts[1]>=10 and counts[2]>=9,'cannot verify lifted rim, handle, claw '+str(counts))
    require(np.linalg.norm(wrist-expected)<.009,'unstable wrist')
    return counts
