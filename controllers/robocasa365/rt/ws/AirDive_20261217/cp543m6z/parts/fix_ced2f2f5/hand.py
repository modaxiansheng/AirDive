"""Feedback execution. Class Hand is taken unchanged from the pick part version M (casa_v6/hold), look() from casa_v4/devices."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan
class Stop(Exception):pass
class Done(Exception):pass
class NoView(Exception):pass
class Hand:
    def __init__(self,v,send,budget,log):
        self.v=v;self.s={k:v[k]for k in('hand','opening','base','quat','arm','rot')};self.send=send;self.budget=budget;self.n=0;self.log=log
        self.q=arm.solve(arm.START,*self.pose(rel=True),pull=.02)[0]
        self.close=0.;self.trail=[];self.mark()
    def mark(self,step=.05):
        """Remember where the hand has been, in world coordinates. The way it came is free, so it is also the way back."""
        p,R=self.pose();w=see.tow(self.s,p)
        if self.trail and np.linalg.norm(w-self.trail[-1][0])<=step:return
        for j in range(len(self.trail)-2):
            # Back near an earlier place: the round trip in between is not part of the way home.
            if np.linalg.norm(w-self.trail[j][0])<.04:del self.trail[j+1:];break
        self.trail.append((w,R))
    def home(self,stage='return'):
        """Back along the hand's own trail to where it started. Never a new straight line through unknown space under wall cabinets."""
        return self.back(0,stage)
    def back(self,k,stage='return',hold=None,cap=.032):
        """Retrace the trail down to its entry k."""
        k=max(0,min(k,len(self.trail)-1));T=self.trail[k:];ok=True;X=np.array([w for w,R in T]+[see.tow(self.s,self.pose()[0])]);use=[0,len(X)-1];todo=[(0,len(X)-1)]
        while todo:
            # Corners only: every skipped point lies within 2.5 cm of the straight piece that replaces it.
            i,j=todo.pop()
            if j-i<2:continue
            u=X[j]-X[i];L=max(np.linalg.norm(u),1e-9);t=np.clip((X[i+1:j]-X[i])@u/L**2,0,1);d=np.linalg.norm(X[i+1:j]-X[i]-t[:,None]*u,axis=1);m=int(d.argmax())
            if d[m]>.025:use.append(i+1+m);todo+=[(i,i+1+m),(i+1+m,j)]
        for i in sorted(use)[::-1][1:]:
            w,R=T[i];a=see.tob(self.s,w)
            if i>0 and np.linalg.norm(a-self.pose()[0])<.05:continue
            ok=self.follow(a,R,stage,tol=.03,rot=.2,slack=-30,trace=False,hold=hold,cap=cap)
        self.trail=self.trail[:k+1];return ok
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
    def follow(self,p1,R1,stage,tol=.006,rot=.06,cap=.032,hold=None,slack=30,spin=.10,pry=None,trace=True):
        """Track a straight line with a moving reference and velocity damping (a level hand answers slowly and used to swing
        3-4 cm past the line). Reports stall, never assumes arrival."""
        p,R=self.pose();a,A=p.copy(),R.copy();L=np.linalg.norm(p1-a);th=Rot.from_matrix(R1@A.T).as_rotvec();ang=np.linalg.norm(th)
        n=max(1,int(np.ceil(max(L/cap,ang/spin))));k=0;acc=np.zeros(3);best=9.;still=0;t=0;past=[];last=p.copy()
        while True:
            p,R=self.pose();e=np.linalg.norm(p1-p);w=np.linalg.norm(Rot.from_matrix(R1@R.T).as_rotvec());v=p-last;last=p
            if k>=n and e<tol and w<rot and(tol>.007 or np.linalg.norm(v)<.0035):break
            f=min(1.,k/n);ref=a+(p1-a)*f
            if np.linalg.norm(ref-p)<.06 or k==0:k=min(n,k+1)
            f=k/n;ref=a+(p1-a)*f;RR=Rot.from_rotvec(th*f).as_matrix()@A
            d=ref-p;acc=np.clip(acc*.9+.15*d,-.02,.02)if k>=n and np.linalg.norm(v)<.002 else acc*.8;damp=7.0*(((p1-a)/max(L,1e-6)if k<n else(p1-p)/max(e,1e-6))*min(.0115,L/n,0.08*e)-v)
            dr=Rot.from_matrix(RR@R.T).as_rotvec()
            self.tick(np.clip(1.15*d+acc+damp,-.05,.05),np.clip(1.1*dr,-.4,.4),stage);t+=1
            if trace:self.mark()
            if hold is not None and self.gap()<hold:self.note(stage,t,p1,'slipped');raise Stop('slipped')
            if pry is not None and self.gap()>pry:self.note(stage,t,p1,'pried');raise Stop('pried')
            score=e+.1*w
            if score<best-.0012 or k<n:best=min(best,score);still=0 if score<=best+1e-9 or k<n else still+1
            else:still+=1
            past.append(p);rest=len(past)>8 and np.linalg.norm(p-past[-9])<.008      # a hand that still swings back to the line has not stalled
            if(still>=14 and rest)or still>=45 or t>n+slack+60:self.note(stage,t,p1,'stall');return False
        self.note(stage,t,p1,'ok');return True
    def note(self,stage,t,goal,res):
        p,R=self.pose();self.log.append(dict(stage=stage,steps=t,error_mm=round(1000*float(np.linalg.norm(goal-p)),1),gap_mm=round(1000*self.gap(),1),result=res))
    def settle(self,p1,R1,stage,n=18):
        """Let the hand come to rest on the grasp pose. It can swing by a centimetre after a long descent, and the pads then close beside or above the object."""
        last=self.pose()[0];v=np.zeros(3)
        for i in range(n):
            p,R=self.pose();self.tick(np.clip(p1-p-5*v,-.035,.035),np.clip(Rot.from_matrix(R1@R.T).as_rotvec(),-.1,.1),stage);q=self.pose()[0]
            if i>=2 and np.linalg.norm(q-last)<.0015 and np.linalg.norm(q-p1)<.007:break
            v=q-last;last=q
        self.note(stage,i+1,p1,'ok')
    def up(self,z,stage,R=None,tol=.02):
        """Raise the hand. Under an overhang it first goes back towards the robot, then up."""
        p,A=self.pose();R=A if R is None else R
        if z<=p[2]+.01 or self.follow(np.r_[p[:2],z],R,stage,tol=tol,slack=-35):return True
        for x in(.42,.32):
            p=self.pose()[0]
            if p[0]>x+.03:self.follow(np.array([x,p[1]*.9,max(p[2]-.03,.95)]),R,'back under',tol=.03,slack=-40)
            p=self.pose()[0]
            if self.follow(np.r_[p[:2],z],R,stage,tol=.03,slack=-35):return True
        return False
    def clear(self,z):
        """Up out of the work area for a free look: a little up, back towards the robot with the hand upright, then the rest. A straight raise from far out ends under wall cabinets."""
        self.home();p,R=self.pose();U=plan.nearest(plan.frame(np.pi/2,0.),R)
        self.follow(np.array([min(p[0],.38),p[1],max(p[2],min(z,1.30))]),U,'raise',tol=.03,rot=.15,slack=-20)
        self.up(z,'raise',U,tol=.03);return U
    def grip(self,close,n,stage,at=None):
        self.close=float(close);p,R=self.pose()if at is None else at;last=9.;same=0;q=None
        for i in range(n):
            o=q;q,A=self.pose();o=q if o is None else o;self.tick(np.clip(p-q-4*(q-o),-.02,.02),np.clip(Rot.from_matrix(R@A.T).as_rotvec(),-.1,.1),stage)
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
        x=(self.s['base'][:2]-b0)@M;self.log.append(dict(stage=stage,steps=t,moved=x.round(3).tolist(),want=goal.tolist()))
        if np.linalg.norm(x)>.03:self.trail=[];self.mark()      # the old trail was a way for the arm from where the robot stood then
        return float(np.linalg.norm(goal-x))<.05
def look(grab,tag,which=('left','right')):
    """Calibrated RGB-D from the named cameras. Never replaced by another view."""
    out=[]
    for c in which:
        try:v=grab(tag+'_'+c,camera=c)
        except TypeError as e:raise NoView('host grab() takes no camera: '+str(e)[:80])
        if v is None or any(v.get(k)is None for k in('rgb','depth','K','T')):raise NoView('host gives no RGB-D from the %s camera'%c)
        out.append((c,v))
    return out
