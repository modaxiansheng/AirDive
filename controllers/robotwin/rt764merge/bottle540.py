"""Read-only RGB-D geometry. An oriented bottle has a body plus a taper, not only a coloured patch."""
import numpy as np, cv2
from dataclasses import dataclass
from airdive.geometry import crop
from airdive.planner import PlanningError
def need(x,why):
    if not x:raise PlanningError(why)
@dataclass
class Body:
    xy: np.ndarray
    length: float
    width: float
    axis: np.ndarray
    box: tuple
    profile: list
    observed: np.ndarray
    @property
    def yaw(self):return float(np.arctan2(self.axis[1],self.axis[0]))
    @property
    def half_width(self):return self.width*.5
def geometry(obs):
    p,ok=crop(obs.camera,(0,0,1000,1000))
    dz=p[...,2]-obs.table_z
    floor=ok&(np.abs(dz)<.004)
    need(floor.sum()>=100,'no stable reference plane')
    n,lab,stat,_=cv2.connectedComponentsWithStats((ok&(dz>.006)&(dz<.12)).astype(np.uint8))
    H,W=dz.shape;out=[]
    for label in range(1,n):
        x,y,w,h,count=stat[label]
        if count<120 or x<=1 or y<=1 or x+w>=W-1 or y+h>=H-1:continue
        q=p[lab==label]
        xy=q[:,:2];z=q[:,2]-obs.table_z
        height=float(np.quantile(z,.966))
        if not .033<height<.083:continue
        ev,U=np.linalg.eigh(np.cov(xy.T))
        if ev[0]<=0 or ev[1]<3*ev[0]:continue
        axis=U[:,1];side=U[:,0]
        a=xy@axis;b=xy@side
        lo,hi=np.quantile(a,[.005,.995]);length=hi-lo
        if not .115<length<.315 or not 2.<length/height<6.:continue
        sections=[];u=(a-lo)/length
        for start,stop in ((.01,.15),(.19,.81),(.85,.99)):
            chosen=(u>start)&(u<stop)
            if chosen.sum()<15:break
            sections.append([float(np.quantile(z[chosen],.95)),float(np.ptp(np.quantile(b[chosen],[.01,.99])))])
        if len(sections)!=3:continue
        left,core,right=np.asarray(sections)
        if abs(left[0]-right[0])<.005 or abs(left[1]-right[1])<.006:continue
        if (left[0]-right[0])*(left[1]-right[1])<=0:continue
        if not .53<core[1]/height<1.35:continue
        if not min(left[1],right[1])<.84*core[1]:continue
        # Maximal-height points trace the barrel centre, free from depth-side bias.
        upper=(z>=height-.009)&(u>.24)&(u<.76)
        if upper.sum()<30:continue
        transverse=np.quantile(b[upper],[.025,.975]).mean()
        center=axis*((lo+hi)*.5)+side*transverse
        if left[1]<right[1]:axis=-axis;sections.reverse()
        # Require observed support on either side of the object's midsection.
        floor_xy=p[floor,:2]-center
        if not all(np.count_nonzero((np.abs(floor_xy@axis)<.045)&(sense*(floor_xy@side)>.64*height)&(sense*(floor_xy@side)<1.95*height))>=20 for sense in (-1,1)):continue
        out.append(Body(center,float(length),height,axis,tuple(np.array([x,y,x+w,y+h])*1000/[W,H,W,H]),sections,lab==label))
    return out
def held(obs,b,point):
    """Check visible longitudinal body strips at measured hand height, outside the two jaws."""
    cloud,ok=crop(obs.camera,(0,0,1000,1000));v=cloud[ok]-point
    u=v[:,:2]@b.axis;normal=np.array([-b.axis[1],b.axis[0]])
    rr=np.hypot(v[:,:2]@normal,v[:,2])
    visible=(rr<.77*b.width)&(rr>.21*b.width)&(np.abs(u)>.18*b.length)&(np.abs(u)<.51*b.length)
    ends=[int((visible&(sign*u>0)).sum())for sign in (-1,1)]
    return ends
def choose(request,b,arms):
    # The hand approaches from the wider base, so the wrist rotates behind the bottle,
    # with the cap pointing up and away from the acting shoulder.
    sides={k:float((arm.xyz[:2]-b.xy)@b.axis) for k,arm in arms.items()}
    root=min(sides,key=sides.get)
    need(sides[root]<-b.length*.5 and max(sides.values())>b.length*.4,'ambiguous approach side')
    need(request.arm is None or request.arm==root,'hand conflicts with measured free approach')
    return root
def waypoints(obs,b,arm):
    z=obs.table_z
    home=np.array(obs.arms[arm].xyz)
    need(.13<home[2]-z<.38,'bad raised reference')
    point=np.r_[b.xy,z+b.width*.48]
    above=z+max(.167,b.length*.5+.050)
    xy=b.xy
    upright=b.xy*.31+home[:2]*.69
    upright[1]=b.xy[1]*.80+home[1]*.20
    raised=min(home[2]+.02,above+.06)
    # Closed lifts and staged rotation reduce passive translation of the grasped shaft.
    path=[('approach',np.r_[xy,above],1.,0.),('lower',point,1.,0.),
        ('grasp',point,0.,0.),('lift',np.r_[xy,above],0.,0.)]
    for angle,ratio in ((.38,.15),(.78,.32),(1.18,.48),(np.pi/2,.61),(np.pi/2,.82),(np.pi/2,1.)):
        path.append(('orient' if ratio<=.61 else 'carry',
            np.r_[xy+(upright-xy)*ratio,above+(raised-above)*ratio],0.,angle))
    need(np.linalg.norm(home-point)<.63 and np.linalg.norm(home[:2]-xy)<.53,'outside reach')
    # Conservative pre-contact corridor; ignore the object inside its own horizontal footprint.
    p,m=crop(obs.camera,(0,0,1000,1000))
    valid=p[m];offset=valid[:,:2]-xy
    obstacle=(valid[:,2]>z+.08)&(valid[:,2]<raised+b.length*.6)
    normal=np.array([-b.axis[1],b.axis[0]])
    blocked=(np.abs(offset@normal)<.078)&(np.abs(offset@b.axis)<.042)&obstacle
    need(not np.any(blocked),'obstructed descent')
    # Check the projected swept tip and base against observed clutter, leaving only
    # the active wrist and the exact observed surface moving with the hand out.
    foreign=(np.linalg.norm(valid[:,:2]-home[:2],axis=1)>.075)&~b.observed[m]
    for _,pnt,_,angle in path[4:]:
        u=np.array([*b.axis*np.cos(angle),np.sin(angle)])
        need(pnt[2]-abs(u[2])*b.length/2-b.width/2>z+.012,'insufficient lift clearance')
        v=valid[foreign]-pnt
        t=np.clip(v@u,-b.length*.5,b.length*.5)
        near=np.linalg.norm(v-t[:,None]*u,axis=1)<b.width*.5+.008
        need(np.count_nonzero(near)<3,'unexpected obstacle in transfer')
    return path
