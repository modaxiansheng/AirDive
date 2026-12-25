"""Shared by drawer.py and oven.py: fused views, collision-checked way to a contact pose, choice of the place to stand."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan
from hand import Hand,Stop,Done,look
class Job:
    def __init__(self,text,v,send,grab,budget):
        self.text,self.grab=text,grab;self.log=[];self.note=dict(log=self.log,looks=[]);self.h=Hand(v,send,budget,self.log);self.k=0;self.z0=float(v['base'][2])
    def scene(self,which=('left','right')):
        self.k+=1;S=see.Scene()
        for c,v in look(self.grab,'v%d'%self.k,which):S.add(v,self.h.q,c)
        return S
    def ways(self,P,goals,shifts,tail=None,opening=.08,vertical=False,limit=60000,tight=False):
        """goals: list of (p,R,cost) in the present base frame. shifts: base moves to consider. tail(p,R)->later poses that must stay in reach
        (inverse kinematics only). Returns the cheapest (cost,shift,p,R,way) or None. Planning effort is counted in steps, not seconds."""
        h=self.h;p0,R0=h.pose();best=None;why={};arm.WORK[0]=0
        for sh in sorted(shifts,key=lambda s:np.linalg.norm(s)):
            c0=.6*np.linalg.norm(sh)+(.25 if np.linalg.norm(sh)>.01 else 0.);o=np.array([*sh,0.])
            if best and c0>=best[0]:continue
            rt=plan.Router(P-o,self.z0,h.q);rt.limit=arm.WORK[0]+limit//6;far=np.linalg.norm(sh)>.01;rt.margin=.10 if far else .03;rt.tight=tight and not far      # a place that is only just good enough on paper is not good enough after the drive
            for p,R,c in sorted(goals,key=lambda g:g[2]):
                if best and c0+c>=best[0]:break
                R=plan.nearest(R,R0)
                try:
                    q=p-o
                    if tail:
                        qq=arm.solve(arm.START,q-[0,0,self.z0],R,n=80)[0];bad=None
                        for a,A in tail(q,R):
                            qq,e,r,l=arm.solve(qq,a-[0,0,self.z0],A,n=40)
                            if e>.012 or r>.12 or l<(.07 if far else .015):bad='tail';break
                        if bad:why[bad]=why.get(bad,0)+1;continue
                    w,n=rt.go(h.q,p0,R0,q,R,opening,vertical=vertical)
                except plan.Exhausted:why['work']=why.get('work',0)+1;break
                if w:best=(c0+c,sh,q,R,w['way']);break
                k=str(n[-1][2]if isinstance(n[-1],tuple)else n[-1]);why[k]=why.get(k,0)+1
        self.note.setdefault('why',[]).append(why);return best
    def move(self,way,stage,tol=.02,last=.006,cap=.032):
        ok=True
        for i,(p,R)in enumerate(way):
            e=i==len(way)-1;ok=self.h.follow(p,R,stage,tol=last if e else tol,rot=.06 if e else .15,cap=cap)
        return ok
    def push(self,p,R,stage,n):
        """Constant pull towards a pose that may never be reached, for n steps."""
        for _ in range(n):
            a,A=self.h.pose();self.h.tick(np.clip(p-a,-.05,.05),np.clip(Rot.from_matrix(R@A.T).as_rotvec(),-.3,.3),stage)
def level(tilt,up=True):
    """Hand frame pointing forward and tilted down by tilt. Pads close vertically (up) or sideways."""
    z=np.array([np.cos(tilt),0.,-np.sin(tilt)]);x=np.array([np.sin(tilt),0.,np.cos(tilt)])if up else np.array([0.,1.,0.]);return np.stack((x,np.cross(z,x),z),1)
