"""Eight analytic seeds, exact batched CAD refinement, original FK tolerance.
Kinematics and arm must be the previously verified ALOHA models.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import arm

def wrap(q):return (np.asarray(q)+np.pi)%(2*np.pi)-np.pi

class Analytic:
    def __init__(self,k):
        self.k=k
        self.seq=k.seq
        self.axes=np.array([a for xyz,r,a in k.seq[2:]])
        if not np.array_equal(self.axes,np.eye(3)[[2,1,1,1,2,0]]):raise ValueError('unsupported revolute axes')
        self.v=np.stack([v for v,r,a in self.seq])
        _,_,trace=arm.fk(self.seq,np.zeros(6))
        self.centre=trace[2][0]+[0.,0.,self.v[3,2]]
        self.base=trace[2][1]
        self.side=self.v[3,1]+self.v[4,1]-self.v[5,1]-self.v[6,1]
        self.l1=-self.v[4,0]
        self.l2=np.linalg.norm(self.v[5,[0,2]])
        self.offset=np.arctan2(self.v[5,2],self.v[5,0])
        if (min(self.l1,self.l2)<.20 or abs(self.v[6,2]+self.v[7,2])>1e-12 or
            self.v[7,1]!=0. or abs(self.v[4,2])>1e-12):raise ValueError('unsupported wrist')
    def initial(self,pt,orient):
        # Parallel 2/3/4 axes, omit the two small fixed CAD rotations only here.
        tgt=self.base.T@orient
        wrist=self.base.T@(pt-self.centre)-self.v[7,0]*tgt[:,0]
        rho=np.linalg.norm(wrist[:2])
        if rho<1.e-9:return np.zeros((8,6))
        phi=np.arctan2(wrist[1],wrist[0]);d=np.arcsin(np.clip(self.side/rho,-1.,1.))
        q1=np.repeat([phi-d,phi-np.pi+d],4)
        c=np.cos(q1);s=np.sin(q1)
        # Axis X sets the rotation around joint 4 and the wrist azimuth.
        ux=c*tgt[0,0]+s*tgt[1,0];uy=-s*tgt[0,0]+c*tgt[1,0];uz=tgt[2,0]
        A=np.arctan2(-uz,ux)+np.tile([0.,0.,np.pi,np.pi],2)
        q5=np.arctan2(-uy,np.hypot(ux,uz)*np.tile([1.,1.,-1.,-1.],2))
        X=c*wrist[0]+s*wrist[1]-self.v[3,0]-self.v[6,0]*np.cos(A)
        Y=-wrist[2]-self.v[6,0]*np.sin(A)
        beta=np.tile([-1.,1.],4)*np.arccos(np.clip((X*X+Y*Y-self.l1**2-self.l2**2)/(2*self.l1*self.l2),-1.,1.))
        angle=np.arctan2(Y,X)-np.arctan2(self.l2*np.sin(beta),self.l1+self.l2*np.cos(beta))
        q2=angle-np.pi; A3=angle+beta-self.offset
        q3=q2-A3;q4=A3-A
        partial=Rotation.from_euler('ZYZ',np.stack([q1,A,-q5],axis=1)).as_matrix()
        local=partial.swapaxes(1,2)@tgt
        q6=np.arctan2(local[:,2,1],local[:,1,1])
        return wrap(np.stack([q1,q2,q3,q4,q5,q6],axis=1))

    def refine(self,q,pt,rot):
        # Same 3 + 9 weighted least-squares residual and Jacobian as verify.py.
        for _ in range(8):
            _,_,seq=arm.fk(self.seq,q)
            p,R=seq[-1]
            loss=np.c_[pt-p,(rot-R).reshape(len(q),9)*.1]
            if np.max(abs(loss))<1.e-9:break
            Rj=np.stack([v for _,v in seq[2:]],axis=1)
            a=np.einsum('bjik,jk->bji',Rj,self.axes)
            points=np.stack([v for v,_ in seq[2:]],axis=1)
            D1=np.cross(a,p[:,None]-points)
            D2=np.cross(a[:,:,None,:],R.swapaxes(1,2)[:,None]).swapaxes(-2,-1).reshape(len(q),6,9)
            d=np.concatenate([D1,D2*.1],axis=-1)
            step=np.linalg.solve(d@d.swapaxes(1,2)+np.eye(6)*1.e-9,d@loss[...,None])[...,0]
            q=wrap(q+step/np.maximum(1.,np.linalg.norm(step,axis=1,keepdims=True)/.45))
        return q

    def solve(self,v):
        v=np.asarray(v,float)
        if v.ndim!=1 or len(v)not in (7,8)or not np.isfinite(v).all() or abs(np.linalg.norm(v[3:7])-1.)>1.e-4:
            raise ValueError('invalid EE')
        pt=v[:3];rot=Rotation.from_quat(np.roll(v[3:7],-1)).as_matrix()
        q=self.refine(self.initial(pt,rot),pt,rot)
        if not np.isfinite(q).all():raise ValueError('invalid candidate')
        _,_,seq=arm.fk(self.seq,q);p,R=seq[-1]
        pos=np.linalg.norm(p-pt,axis=1)
        ang=Rotation.from_matrix(rot.T@R).magnitude()
        out=[]
        for i,t in enumerate(q):
            success=bool(pos[i]<.0005 and ang[i]<np.deg2rad(.5))
            out.append(dict(index=i,q=t.tolist(),success=success,px_err_m=float(pos[i]),angle_rad=float(ang[i]),
                gap=self.k.margins(t)if success else None))
        return out
