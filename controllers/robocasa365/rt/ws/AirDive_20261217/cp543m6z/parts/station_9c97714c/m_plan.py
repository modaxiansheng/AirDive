"""Grasp, placement and collision-checked hand routes over a measured point cloud."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot,Slerp
import m_arm as arm
OPEN=.080
def thin(P,s=.010):
    k=np.unique(np.floor(P/s).astype(int),axis=0,return_index=True)[1];return P[k]
def frame(yaw,tilt=0.):
    a=np.array([np.cos(yaw),np.sin(yaw),0.]);s=np.cross(a,[0,0,1.])
    z=np.cos(tilt)*np.array([0,0,-1.])+np.sin(tilt)*s
    return np.stack((a,np.cross(z,a),z),1)
def nearest(R,ref):
    F=R@np.diag([-1.,-1.,1.]);return R if np.trace(R.T@ref)>=np.trace(F.T@ref) else F
def touching(P,p,R,opening,margin=.006,palm=.008,sweep=0.):
    """Counts of measured points in the palm and the fingers. sweep extends the volume back along the approach."""
    L=(P-p)@R;n=[]
    for i,(lo,hi) in enumerate(arm.hand_parts(opening)):
        m=palm if i==0 else margin;a=lo-m;b=hi+m
        if i:b[2]=hi[2]+min(m,.002)
        a=a.copy();a[2]-=sweep;n.append(int(((L>a)&(L<b)).all(1).sum()))
    return n
def body(P,q,z0,pad=.004):
    n=0;x=P-[0,0,z0]
    for a,b,r in arm.capsules(q)[2:]:n+=int((arm.distance(x,a,b)<r+pad).sum())
    return n
def solid(obj,support,s=.005):
    """Visible surface points plus the unseen material below them, down to the support. A dome keeps its widest measured width further down."""
    o=thin(obj,s);n=int(min(40,max(1,np.ceil((o[:,2].max()-support)/s))));k=np.arange(n+1)*s
    E=np.repeat(o,n+1,0);E[:,2]-=np.tile(k,len(o));return E[(E[:,2]>=support)|(np.tile(k,len(o))==0)]
def contact(L,tol=.004):
    """Share of a pad that would touch, as the smaller of both sides. L: object points in the hand frame. A wedge, a corner, a dome above
    its widest line and a handle that widens into a head all touch with one edge of the pad only, and are squeezed out."""
    k=(abs(L[:,1])<.0106)&(L[:,2]>-.0200)&(L[:,2]<.0093)&(abs(L[:,0])<.042);x,y,z=L[k].T
    if len(x)<6:return 0.
    c=((y+.0106)/.0053).astype(int).clip(0,3)*4+((z+.0200)/.00733).astype(int).clip(0,3);hi=np.full(16,-9.);lo=np.full(16,9.);np.maximum.at(hi,c,x);np.minimum.at(lo,c,x)
    return float(min((hi>hi.max()-tol).mean(),(lo<lo.min()+tol).mean()))
def grasps(obj,support,scene,top=None,yaws=12,tilts=(0.,),depth=.032,wmax=.074,floor_gap=.004,avoid=(),low_gap=.002,flat_hand=.12,palm=.004,lever=None,weak=None,low_part=None,raised=None):
    """Pads straddle the visible object. obj and scene are base-frame points, the object already removed from scene.
    The palm must stay clear of the object itself on the way in. avoid: earlier grasps that lost the object, as (p minus object centre, yaw)."""
    c0=np.median(obj,axis=0);scene=scene[np.linalg.norm(scene-c0,axis=1)<.30+np.ptp(obj,axis=0).max()/2]
    out=[];top=float(np.quantile(obj[:,2],.995));ext=np.ptp(obj[:,:2],axis=0).max();E=solid(obj,support)
    cm=E.mean(0)             # middle of the seen volume: where the weight is, for a thing of one material
    for yaw in np.arange(yaws)*np.pi/yaws:
        for tilt in tilts:
            R=frame(yaw,tilt);L=(E-c0)@R;V0=(obj-c0)@R
            ys=[0.] if ext<.09 else list(np.quantile(V0[:,1],[.1,.2,.35,.5,.65,.8,.9]))
            if abs(R[2,1])>.6:ys=sorted({y-np.sign(R[2,1])*k for y in(ys if ext<.09 else ys[2:5])for k in(0.,.010,.020,.030)})      # a level hand may also hold lower than the visible top
            for y in ys:
                near=L[abs(L[:,1]-y)<.013]
                if len(near)<6 or (abs(V0[:,1]-y)<.016).sum()<4 and abs(R[2,1])<=.6:continue
                # The rubber pad ends 5 mm above the finger tip. A part that rises less than low_part over its support meets only the pad's
                # lowest edge, and only when the tips go down to the support and that edge lies level.
                here=obj[abs(V0[:,1]-y)<.013][:,2];rise=float(np.quantile(here,.95))-support if len(here)else 0.;flat_part=low_part is not None and len(here)>0 and rise<low_part;gap=0. if flat_part or(raised is not None and rise<.026)else low_gap
                # tip depth: below the visible top, but above the support
                zt=near[:,2].min();drop=(top-support-floor_gap)/max(.5,-R[2,2]);full=min(depth-.006,max(.006,drop-.0093));used=set()
                for site in (zt+full,zt+min(full,.018),zt+min(full,.011)):
                    if round(site,4)in used:continue
                    used.add(round(site,4));grip=near[(near[:,2]<site+.012)]
                    if len(grip)<5:continue
                    lo,hi=np.quantile(grip[:,0],[.01,.99]);w=hi-lo
                    if w>wmax:continue
                    p=c0+R@np.array([(lo+hi)/2,y,site]);low=p[2]-.0093*(-R[2,2])-.0106*abs(R[2,1])
                    if low<support+gap:p=p+np.array([0,0,support+gap-low])
                    if touching(obj,p,R,OPEN,0.,palm,.06)[0]>1:continue      # the palm would push the object away
                    hit=touching(scene,p,R,OPEN,.003,.004,.06)
                    deep=min(1.,(site-zt)/.018);pad=contact(L-np.array([(lo+hi)/2,y,0.])-np.array([0.,0.,(p-c0)@R[:,2]]))
                    score=-1.*w/.08-flat_hand*abs(tilt)-(.3*min(2.,np.linalg.norm((p-c0)[:2])/.05)if lever is None else lever*min(2.,np.linalg.norm((p-cm)[:2])/.05))+.3*deep+1.8*min(pad,.75)-.25*min(sum(hit),12)
                    if weak is not None and pad<weak:score-=1.5      # the pads bear on a fifth of their face or less: measured, such a hold almost never lasts
                    if flat_part:score-=3.0*abs(tilt)
                    # The pad is 16 mm tall and its middle is 13 mm above the finger tip. A part that lies lower than 26 mm has its widest line under
                    # the middle of the pad even with the tips on the floor, and is squeezed out downwards. A part that stands higher is held by the whole pad.
                    if raised is not None:score+=raised*min(1.,max(0.,(rise-.015)/.020))
                    score-=sum(1.2 if len(a)>2 and np.linalg.norm(p-c0-a[0])<a[2] else .8*(np.linalg.norm(p-c0-a[0])<.02 and abs(np.sin(yaw-a[1]))<.3)for a in avoid)
                    out.append(dict(pad=pad,p=p,R=R,width=float(w),hit=hit,score=float(score),yaw=float(yaw),tilt=float(tilt),under=float(p[2]-support),top=float(top-p[2])))
    if out:
        e,V=np.linalg.eigh(np.cov((obj[:,:2]-c0[:2]).T));k=np.sqrt(max(e[1],1e-12)/max(e[0],1e-9))
        if k>1.6:
            for a in out:a['score']-=1.5*(1-abs(np.dot(a['R'][:2,0],V[:,0])))
        # Prefer the pads square to a slab's faces instead of across its corners.
        w0=min(a['width']for a in out if len(out))
        for a in out:a['score']-=.7*min(1.5,a['width']/max(.012,w0)-1.)*(1. if ext>.05 else .4)
    out.sort(key=lambda a:-a['score']);return out
class Exhausted(Exception):pass
class Router:
    tight=False              # second pass: smaller clearances, only when the normal pass finds nothing
    margin=.03               # rad kept from every joint limit. Close to a limit the real arm lags behind its command
    limit=None               # arm.WORK value at which planning gives up. Independent of the clock, so a pause changes nothing
    def __init__(self,scene,z0,q,clear=.045):
        self.P=thin(scene,.012);self.z0=z0;self.q=q
        x=self.P-[0,0,z0]
        # Ignore anything already inside the measured start volume: it is residual robot surface.
        self.start=np.zeros(len(x),bool)
        for a,b,r in arm.capsules(q):self.start|=arm.distance(x,a,b)<r+clear
        p,R=arm.chain(q)[:2];self.start|=np.linalg.norm(x-p+R[:,2]*.06,axis=1)<.11+clear
        self.P=self.P[~self.start]
    def leg(self,q,a,Ra,b,Rb,opening,load=None,step=.035,near=False,tolerate=2,freed=False):
        """Joint-continuous straight hand motion. Returns end joints or the reason it is not usable."""
        self.spend(3)
        d=np.linalg.norm(b-a);t=Rot.from_matrix(Rb@Ra.T).magnitude();n=max(1,int(np.ceil(max(d/step,t/.25))));s=Slerp([0,1],Rot.from_matrix([Ra,Rb]))
        fs=np.arange(1,n+1)/n;Rs=s(fs).as_matrix();ps=a+(b-a)*fs[:,None]
        c=(a+b)/2;P=self.P[np.linalg.norm(self.P-c,axis=1)<d/2+.24]
        wide=.003 if self.tight else .008;pad=-.010 if self.tight else .004   # the link capsules are 10 to 20 mm wider than the links
        # Hand and payload volumes first, coarse to fine, because they need no inverse kinematics.
        for k in sorted(range(n),key=lambda k:(k%3!=2 and k!=n-1,k)):
            p,R=ps[k],Rs[k];last=(near and np.linalg.norm(b-p)<.075)or(freed and np.linalg.norm(p-a)<.075)
            if len(P):
                h=touching(P,p,R,opening,.002 if last else wide,.003 if last else wide+.002)
                if sum(h)>tolerate:return None,'hand',float(fs[k]),0.
                if load is not None and not(near and np.linalg.norm(b-p)<.03):
                    L=(P-p)@R;m=.002 if last else wide
                    if int(((L>load[0]-m)&(L<load[1]+m)).all(1).sum())>tolerate:return None,'load',float(fs[k]),0.
        worst=9.;W=self.P[np.linalg.norm(self.P-c,axis=1)<d/2+.75]
        for k in range(n):
            q,e,r,lim=arm.solve(q,ps[k]-[0,0,self.z0],Rs[k],n=25);worst=min(worst,lim)
            if e>.006 or r>.05:return None,'reach',float(fs[k]),worst
            if lim<self.margin:return None,'joint limit',float(fs[k]),worst
            if (k%2 or k==n-1) and body(W,q,self.z0,pad)>tolerate:return None,'arm',float(fs[k]),worst
        return q,'ok',1.,worst
    def spend(self,k):
        arm.WORK[0]+=k
        if self.limit is not None and arm.WORK[0]>self.limit:raise Exhausted
    def end(self,q,p1,R1,opening,tolerate=2):
        self.spend(3)            # the cheap volume test comes first, inverse kinematics last
        if sum(touching(self.P,p1,R1,opening,.001,.002))>tolerate+2:return 'end hand'
        x=p1-[0,0,self.z0]
        if np.linalg.norm(x-R1[:,2]*arm.TOOL-[0,0,.333])>.82:return 'end reach'
        qe,e,r_,lim=arm.solve(q,x,R1,n=80)
        if e>.006 or r_>.05:return 'end reach'
        if lim<self.margin-.01:return 'end limit'
        if body(self.P,qe,self.z0,-.010 if self.tight else .004)>tolerate:return 'end arm'
    def ends(self,q,goals,tolerate=2):
        """end() for a list of (p,R,opening), with one batched inverse-kinematics call. Same verdicts."""
        out=[None]*len(goals);keep=[]
        for k,(p,R,o)in enumerate(goals):
            self.spend(1)
            if np.linalg.norm(p-[0,0,self.z0]-R[:,2]*arm.TOOL-[0,0,.333])>.82:out[k]='end reach'
            elif sum(touching(self.P,p,R,o,.001,.002))>tolerate+2:out[k]='end hand'
            else:keep.append(k)
        if keep:
            Q,e,w,lim=arm.solve_many(q,np.array([goals[k][0]for k in keep])-[0,0,self.z0],np.array([goals[k][1]for k in keep]),80)
            for i,k in enumerate(keep):
                if e[i]>.006 or w[i]>.05:out[k]='end reach'
                elif lim[i]<self.margin-.01:out[k]='end limit'
                else:
                    self.spend(1)
                    if body(self.P,Q[i],self.z0,-.010 if self.tight else .004)>tolerate:out[k]='end arm'
        self.spend(0);return out
    def go(self,q,p0,R0,p1,R1,opening,load=None,lift=0.,vertical=True,tolerate=2,checked=False,pull=0.,top=0.):
        """Lift (after a pull towards the robot when the payload lies under a counter edge), cross and enter. Tries the direct entry first, then level crossings, then a tuck towards the robot."""
        notes=[];bad=None if checked else self.end(q,p1,R1,opening,tolerate)
        if bad:return None,[bad]
        z=R1[:,2] if not vertical else np.array([0,0,-1.]);lead=([p0+[0,0,.02],p0+[-pull,0,.02]]if pull else[])+([p0+[-pull,0,lift]]if lift else[]);s0=lead[-1]if lead else p0;pre=p1-.10*z;W=[]
        W.append([(pre,R1)])
        if vertical or load is not None:W.append([(p1-.05*z,R1)])
        # top: the hand crosses no lower than this. A thing that hangs from the pads needs that room over the edge it crosses.
        for h in np.unique(np.round(np.clip([pre[2]+.02,s0[2],pre[2]+.10,pre[2]+.18],max(pre[2],s0[2]-.02*(load is None),top),1.75),2)):
            W.append([(np.r_[s0[:2],h],R0),(np.r_[pre[:2],h],R1),(pre,R1)])
            W.append([(np.r_[.30,s0[1],h],R0),(np.r_[.30,np.clip(pre[1],-.5,.5),h],R1),(pre,R1)])
        plain=len(W)
        if load is not None and lift:
            # Something hangs over the payload, for instance a tap. Slide out from under it before rising.
            for m in((-.07,0.),(0.,.12),(0.,-.12),(-.07,.12),(-.07,-.12)):
                s1=s0+[*m,0.]
                for h in(max(pre[2],s0[2])+.02,pre[2]+.12):W.append([(s1,R0),(np.r_[s1[:2],min(h,1.75)],R0),(np.r_[pre[:2],min(h,1.75)],R1),(pre,R1)])
        for k,way in enumerate(W):
            if k>=plain and not all(x[1]<=len(lead)for x in notes[2:]):break      # the rise itself was not the trouble
            pts=[(x,R0)for x in lead]+way+[(p1,R1)];pts=[x for i,x in enumerate(pts)if i==0 or np.linalg.norm(x[0]-pts[i-1][0])>.004]
            a,Ra,qq=p0,R0,q;ok=True;w=9.
            for i,(b,Rb)in enumerate(pts):
                last=i==len(pts)-1;first=i<len(lead)
                qn,why,f,l=self.leg(qq,a,Ra,b,Rb,opening,load if first and pull and i==len(lead)-1 else None if first else load,near=last,tolerate=tolerate,freed=first)
                w=min(w,l)
                if qn is None:notes.append((k,i,why,round(f,2)));ok=False;break
                a,Ra,qq=b,Rb,qn
            if ok:return dict(way=pts,q=qq,z=float(max(x[0][2]for x in pts[:-1]or pts)),limit=float(w),lead=len(lead)),notes
        return None,notes
