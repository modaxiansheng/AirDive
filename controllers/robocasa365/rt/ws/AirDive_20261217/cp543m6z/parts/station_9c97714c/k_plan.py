"""Grasp, placement and collision-checked hand routes over a measured point cloud."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot,Slerp
import k_arm as arm
OPEN=.080
WORK=[0]                 # straight-motion and end checks done so far. Limits use this count, never a clock, so a paused process loses nothing.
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
EXTRA=[0.]               # more room around the links, asked for beside a vessel that must not be pushed
def body(P,q,z0,pad=.004):
    n=0;x=P-[0,0,z0];pad=pad+EXTRA[0]
    for i,(a,b,r)in enumerate(arm.capsules(q)[2:]):n+=int((arm.distance(x,a,b)<r+(pad if i==0 else pad+.008)).sum())
    return n
def shift_ok(P,d,q,z0):
    """May the base go to d with the arm as it is? The route planner cannot tell: it takes what is near the arm at the start of a route for the arm itself."""
    if np.hypot(*d[:2])<.05:return True
    p,R=arm.chain(q)[:2];p=p+[0,0,z0];P=thin(P,.012);n=lambda Q:body(Q,q,z0,.012)+sum(touching(Q,p,R,OPEN,.008,.010));b=n(P)
    return all(n(P-np.array(d)*f)<=max(3,b if np.hypot(*d[:2])*f<.12 else 3)for f in(.5,1.))
def grasps(obj,support,scene,top=None,yaws=12,tilts=(0.,),depth=.036,wmax=.074,floor_gap=.004,middle=False):
    """Pads straddle the visible object. obj and scene are base-frame points, the object already removed from scene."""
    c0=np.median(obj,axis=0);scene=scene[np.linalg.norm(scene-c0,axis=1)<.30+np.ptp(obj,axis=0).max()/2]
    out=[];top=float(np.quantile(obj[:,2],.995));ext=np.ptp(obj[:,:2],axis=0).max()
    for yaw in np.arange(yaws)*np.pi/yaws:
        for tilt in tilts:
            R=frame(yaw,tilt);L=(obj-c0)@R
            ys=[0.] if ext<.09 else list(np.quantile(L[:,1],[.2,.35,.5,.65,.8]))
            half=support+.5*(top-support)
            if middle and abs(tilt)>.5:      # a leaning hand holds the thing at half height; seen from above, the median lies near its top and the pads slip off
                y0=(half-c0[2])/R[2,1];ys=[y0,.5*y0,*ys]
            for y in ys:
                near=L[abs(L[:,1]-y)<.013]
                if len(near)<6:continue
                # tip depth: below the visible top, but above the support
                zt=near[:,2].min();drop=(top-support-floor_gap)/max(.5,-R[2,2]);full=min(depth-.006,max(.006,drop-.0093));used=set()
                for site in (zt+full,zt+min(full,.018),zt+min(full,.011)):
                    if round(site,4)in used:continue
                    used.add(round(site,4));grip=near[(near[:,2]<site+.012)]
                    if len(grip)<5:continue
                    lo,hi=np.quantile(grip[:,0],[.01,.99]);w=hi-lo
                    if w>wmax:continue
                    p=c0+R@np.array([(lo+hi)/2,y,site])
                    if p[2]-.0093*(-R[2,2])<support+.002:p=p+np.array([0,0,support+.002-(p[2]-.0093*(-R[2,2]))])
                    hit=touching(scene,p,R,OPEN,.003,.004,.06)
                    deep=min(1.,(site-zt)/.018)
                    score=-1.2*w/.08-.12*abs(tilt)-.8*abs(y)/.05*(.05/max(.05,ext))+.6*deep-.25*min(sum(hit),12)-(9.*max(0.,abs(p[2]-half)-.006)if middle and abs(tilt)>.5 else 0.)
                    out.append(dict(p=p,R=R,width=float(w),hit=hit,score=float(score),yaw=float(yaw),tilt=float(tilt),under=float(p[2]-support),top=float(top-p[2])))
    if out:
        e,V=np.linalg.eigh(np.cov((obj[:,:2]-c0[:2]).T));k=np.sqrt(max(e[1],1e-12)/max(e[0],1e-9))
        if k>1.6:
            for a in out:a['score']-=1.5*(1-abs(np.dot(a['R'][:2,0],V[:,0])))
        # Prefer the pads square to a slab's faces instead of across its corners.
        w0=min(a['width']for a in out if len(out))
        for a in out:a['score']-=.7*min(1.5,a['width']/max(.012,w0)-1.)*(1. if ext>.05 else .4)
    out.sort(key=lambda a:-a['score']);return out
STRETCH=-.95             # elbow angle kept bent: near -.47 the arm is straight, and pushed through it the elbow locks at its stop (-.07) with the hand still where it was
class Router:
    wide=.008                # clearance around a payload in free motion; smaller only where the measured opening is lower
    def __init__(self,scene,z0,q,clear=.045):
        self.P=thin(scene,.012);self.z0=z0;self.q=q
        x=self.P-[0,0,z0]
        # Ignore anything already inside the measured start volume: it is residual robot surface.
        self.start=np.zeros(len(x),bool)
        # The elbow is only estimated, the wrist is measured: a cabinet close to the wrist must not be taken for the robot.
        for i,(a,b,r)in enumerate(arm.capsules(q)):self.start|=arm.distance(x,a,b)<r+(clear if i<3 else .014)
        p,R=arm.chain(q)[:2];self.start|=np.linalg.norm(x-p+R[:,2]*.06,axis=1)<.11+.014
        self.P=self.P[~self.start]
    def leg(self,q,a,Ra,b,Rb,opening,load=None,step=.035,near=False,tolerate=2,freed=False):
        """Joint-continuous straight hand motion. Returns end joints or the reason it is not usable."""
        WORK[0]+=1
        d=np.linalg.norm(b-a);t=Rot.from_matrix(Rb@Ra.T).magnitude();n=max(1,int(np.ceil(max(d/step,t/.25))));s=Slerp([0,1],Rot.from_matrix([Ra,Rb]))
        fs=np.arange(1,n+1)/n;Rs=s(fs).as_matrix();ps=a+(b-a)*fs[:,None]
        c=(a+b)/2;P=self.P[np.linalg.norm(self.P-c,axis=1)<d/2+.24]
        # Hand and payload volumes first, coarse to fine, because they need no inverse kinematics.
        for k in sorted(range(n),key=lambda k:(k%3!=2 and k!=n-1,k)):
            p,R=ps[k],Rs[k];last=(near and np.linalg.norm(b-p)<.075)or(freed and np.linalg.norm(p-a)<.075)
            if len(P):
                h=touching(P,p,R,opening,.002 if last else .008,.003 if last else .010)
                if sum(h)>tolerate:return None,'hand',float(fs[k]),0.
                if load is not None and not(near and np.linalg.norm(b-p)<.03):
                    L=(P-p)@R if len(load)==2 else(P-p)@R@load[2];m=.002 if last else self.wide
                    if int(((L>load[0]-m)&(L<load[1]+m)).all(1).sum())>tolerate:return None,'load',float(fs[k]),0.
        worst=9.;W=self.P[np.linalg.norm(self.P-c,axis=1)<d/2+.75]
        for k in range(n):
            q,e,r,lim=arm.solve(q,ps[k]-[0,0,self.z0],Rs[k],n=25);worst=min(worst,lim)
            if e>.006 or r>.05:return None,'reach',float(fs[k]),worst
            if lim<.03:return None,'joint limit',float(fs[k]),worst
            if q[3]>STRETCH:return None,'stretch',float(fs[k]),worst
            if (k%2 or k==n-1) and body(W,q,self.z0)>tolerate:return None,'arm',float(fs[k]),worst
        return q,'ok',1.,worst
    def ends(self,q,goals,tolerate=2):
        """end() for a list of (p,R,opening) with one batched inverse-kinematics call. Cheap tests first."""
        out=[None]*len(goals);keep=[]
        for k,(p,R,o)in enumerate(goals):
            reach=np.linalg.norm(p-[0,0,self.z0]-R[:,2]*arm.TOOL-[0,0,.333])
            if reach>.82:out[k]='end reach'
            elif sum(touching(self.P,p,R,o,.001,.002))>tolerate+2:out[k]='end hand'
            else:keep.append(k)
        if keep:
            WORK[0]+=1+len(keep)//4;Q,e,w,lim=arm.solve_many(q,np.array([goals[k][0]for k in keep])-[0,0,self.z0],np.array([goals[k][1]for k in keep]),80)
            for i,k in enumerate(keep):
                if e[i]>.006 or w[i]>.05:out[k]='end reach'
                elif lim[i]<.02:out[k]='end limit'
                elif Q[i][3]>STRETCH:out[k]='end stretch'
                elif arm.rest(Q[i])[1]<.02:out[k]='end limit'
                elif body(self.P,Q[i],self.z0)>tolerate:out[k]='end arm'
        return out
    def end(self,q,p1,R1,opening,tolerate=2):
        if np.linalg.norm(p1-[0,0,self.z0]-R1[:,2]*arm.TOOL-[0,0,.333])>.82:return 'end reach'
        if sum(touching(self.P,p1,R1,opening,.001,.002))>tolerate+2:return 'end hand'
        for s in(q,arm.START):      # a second start keeps a drifted joint estimate from hiding a reachable pose; the route itself is still followed from q
            WORK[0]+=1;qe,e,r_,lim=arm.solve(s,p1-[0,0,self.z0],R1,n=80)
            if e<=.006 and r_<=.05 and lim>=.02:break
        if e>.006 or r_>.05:return 'end reach'
        if lim<.02:return 'end limit'
        if qe[3]>STRETCH:return 'end stretch'
        if body(self.P,qe,self.z0)>tolerate:return 'end arm'
    def go(self,q,p0,R0,p1,R1,opening,load=None,lift=0.,vertical=True,tolerate=2):
        """Lift, cross and enter. Tries the direct entry first, then level crossings, then a tuck towards the robot."""
        notes=[];bad=self.end(q,p1,R1,opening,tolerate)
        if bad:return None,[bad]
        z=R1[:,2] if not vertical else np.array([0,0,-1.]);s0=p0+[0,0,lift];pre=p1-.10*z;W=[]
        W.append([(pre,R1)])
        if vertical or load is not None:W.append([(p1-.05*z,R1)])
        for h in np.unique(np.round(np.clip([pre[2]+.02,s0[2],pre[2]+.10,pre[2]+.18],max(pre[2],s0[2]-.02*(load is None)),1.75),2)):
            W.append([(np.r_[s0[:2],h],R0),(np.r_[pre[:2],h],R1),(pre,R1)])
            W.append([(np.r_[.30,s0[1],h],R0),(np.r_[.30,np.clip(pre[1],-.5,.5),h],R1),(pre,R1)])
        for k,way in enumerate(W):
            pts=([(s0,R0)]if lift else[])+way+[(p1,R1)];pts=[x for i,x in enumerate(pts)if i==0 or np.linalg.norm(x[0]-pts[i-1][0])>.004]
            a,Ra,qq=p0,R0,q;ok=True;w=9.
            for i,(b,Rb)in enumerate(pts):
                last=i==len(pts)-1;first=i==0 and lift>0
                qn,why,f,l=self.leg(qq,a,Ra,b,Rb,opening,None if first else load,near=last,tolerate=tolerate,freed=first)
                w=min(w,l)
                if qn is None:notes.append((k,i,why,round(f,2)));ok=False;break
                a,Ra,qq=b,Rb,qn
            if ok:return dict(way=pts,q=qq,z=float(max(x[0][2]for x in pts[:-1]or pts)),limit=float(w)),notes
        return None,notes
