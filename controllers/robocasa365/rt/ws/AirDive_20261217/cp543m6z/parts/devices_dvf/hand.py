"""Feedback execution, copied from casa_pick2 (class Hand, look). Tracks poses from proprioception, never assumes arrival."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import arm,see
class Stop(Exception):pass
class Done(Exception):pass
class NoView(Exception):pass
class Hand:
    def __init__(self,v,send,budget,log):
        self.v=v;self.s={k:v[k]for k in('hand','opening','base','quat','arm','rot')};self.send=send;self.budget=budget;self.n=0;self.log=log
        self.q=arm.solve(arm.START,*self.pose(rel=True),pull=.02)[0]
        self.close=0.
    def pose(self,rel=False):
        p=see.tob(self.s,self.s['hand']);return (p-[0,0,self.s['base'][2]]if rel else p),see.handrot(self.s)
    def gap(self):return float(self.s['opening'])*.08
    def tick(self,dp,dr,stage,base=None):
        if self.n>=self.budget:raise Stop('budget')
        cmd={'action.end_effector_position':np.clip(np.asarray(dp)/.05,-1,1),'action.end_effector_rotation':np.clip(np.asarray(dr)/.5,-1,1),
             'action.gripper_close':np.array([float(self.close)]),'action.control_mode':np.array([0. if base is None else 1.]),'action.base_motion':np.zeros(4)if base is None else np.asarray(base,float)}
        done,s=self.send(cmd,stage);self.n+=1;self.s={k:s[k]for k in self.s}
        self.q=arm.solve(self.q,*self.pose(rel=True),n=5)[0]
        if done:raise Done('native end')
    def follow(self,p1,R1,stage,tol=.006,rot=.06,cap=.032,hold=None,slack=30):
        """Track a straight line with a moving reference. Reports stall, never assumes arrival."""
        p,R=self.pose();a,A=p.copy(),R.copy();L=np.linalg.norm(p1-a);th=Rot.from_matrix(R1@A.T).as_rotvec();ang=np.linalg.norm(th)
        n=max(1,int(np.ceil(max(L/cap,ang/.10))));k=0;acc=np.zeros(3);best=9.;still=0;t=0
        while True:
            p,R=self.pose();e=np.linalg.norm(p1-p);w=np.linalg.norm(Rot.from_matrix(R1@R.T).as_rotvec())
            if k>=n and e<tol and w<rot:break
            f=min(1.,k/n);ref=a+(p1-a)*f
            if np.linalg.norm(ref-p)<.06 or k==0:k=min(n,k+1)
            f=k/n;ref=a+(p1-a)*f;RR=Rot.from_rotvec(th*f).as_matrix()@A
            d=ref-p;acc=np.clip(acc*.9+.15*d,-.02,.02)if k>=n else np.zeros(3)
            dr=Rot.from_matrix(RR@R.T).as_rotvec()
            self.tick(np.clip(1.15*d+acc,-.05,.05),np.clip(1.1*dr,-.4,.4),stage);t+=1
            if hold is not None and self.gap()<hold:self.note(stage,t,p1,'slipped');raise Stop('slipped')
            score=e+.1*w
            if score<best-.0012 or k<n:best=min(best,score);still=0 if score<=best+1e-9 or k<n else still+1
            else:still+=1
            if still>=14 or t>n+slack+60:self.note(stage,t,p1,'stall');return False
        self.note(stage,t,p1,'ok');return True
    def note(self,stage,t,goal,res):
        p,R=self.pose();self.log.append(dict(stage=stage,steps=t,error_mm=round(1000*float(np.linalg.norm(goal-p)),1),gap_mm=round(1000*self.gap(),1),result=res))
    def grip(self,close,n,stage):
        self.close=float(close);p,R=self.pose();last=9.;same=0
        for i in range(n):
            q,A=self.pose();self.tick(np.clip(p-q,-.01,.01),np.clip(Rot.from_matrix(R@A.T).as_rotvec(),-.1,.1),stage)
            g=self.gap();same=same+1 if abs(g-last)<.0004 else 0;last=g
            if same>=4 and i>=7:break
        self.note(stage,i+1,p,'ok')
    def drive(self,off,stage='base'):
        """Closed-loop planar base shift, measured by the base pose."""
        b0=self.s['base'][:2].astype(float).copy();M=see.yawmat(self.s['quat'])[:2,:2];goal=np.asarray(off,float);last=0.;still=0
        for t in range(110):
            x=(self.s['base'][:2]-b0)@M;e=goal-x;d=np.linalg.norm(e)
            if d<.012:break
            v=e/d*np.clip(.235+10.*d,.28,.70)      # the base hardly moves below a command of .25
            self.tick(np.zeros(3),np.zeros(3),stage,np.r_[v,0.,0.])
            y=(self.s['base'][:2]-b0)@M;still=still+1 if np.linalg.norm(y-x)<.0008 else 0
            if still>12:break
        for _ in range(3):self.tick(np.zeros(3),np.zeros(3),stage,np.zeros(4))
        x=(self.s['base'][:2]-b0)@M;self.log.append(dict(stage=stage,steps=t,moved=x.round(3).tolist(),want=goal.tolist()));return float(np.linalg.norm(goal-x))<.05
def look(grab,tag,which=('left','right')):
    """Calibrated RGB-D from the named cameras. Never replaced by another view."""
    out=[]
    for c in which:
        try:v=grab(tag+'_'+c,camera=c)
        except TypeError as e:raise NoView('host grab() takes no camera: '+str(e)[:80])
        if v is None or any(v.get(k)is None for k in('rgb','depth','K','T')):raise NoView('host gives no RGB-D from the %s camera'%c)
        out.append((c,v))
    return out
