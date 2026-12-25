"""Outer bound for this exact arm and a specified downward inclination.
A negative value excludes exact targeting under the nominal CAD constraints.
Positive values do not certify contact, collision safety, IK, or successful control.
"""
from dataclasses import dataclass
import numpy as np
import arm

@dataclass
class Bound:
    model:arm.Arm
    shoulder:float
    links:float
    wrist:float
    eps:float
    @classmethod
    def load(cls,seq):
        m=arm.parameters(seq)
        v=np.stack([p for p,r,a in seq]);r=np.stack([r for p,r,a in seq])
        assert np.allclose(r[7][:,0],[1.,0.,0.],rtol=0.,atol=1e-14)
        assert np.array_equal(r[6][:,2],[0.,0.,1.])
        assert all(np.allclose(r[i][:,2],[0.,0.,1.],rtol=0.,atol=1e-14) for i in range(3))
        assert v[6,0]>0. and v[6,2]==-v[7,2]and v[7,1]==0.
        # p = shoulder_xy + two links + v6y*y4 + L*x4 + T*tool_axis.
        return cls(m,float(np.linalg.norm(v[3,:2])),
            float(np.linalg.norm(v[4])+np.linalg.norm(v[5])+abs(v[6,1])),
            float(v[6,0]),float(np.linalg.norm(r[4][[0,2],1])))
    def slack(self,xyz,angle):
        v=np.asarray(xyz,dtype=float)-self.model.centre
        a=np.asarray(angle,dtype=float)
        if (v.shape[-1]!=3 or not np.isfinite(v).all()or not np.isfinite(a).all()
            or np.any(a<0) or np.any(a>np.pi/2)):raise ValueError('invalid target or inclination')
        radial=np.linalg.norm(v[...,:2],axis=-1)
        z=v[...,2]
        T,L=self.model.tip,self.wrist
        c=np.cos(a);s=np.sin(a)
        # u=tool_axis=cos(phi)*x4+sin(phi)*y4, |y4_z|<=eps.
        # For c>eps, x4_z and cos(phi) have opposite signs and |cos(phi)|>=c-eps.
        # Orthogonality gives x4_z**2 + y4_z**2 >= c**2.
        h=np.sqrt(np.maximum(0.,c*c-self.eps*self.eps))
        radius=np.sqrt(np.maximum(0.,1.-h*h))
        independent=T*s+L*radius
        # Case x4_z >= h. Opposite vector directions restrict horizontal gain.
        norm2=T*T+L*L-2*T*L*np.maximum(0.,c-self.eps)
        zmin=np.maximum(T*c-L,0.)
        horizontal=np.sqrt(np.maximum(0.,norm2-zmin*zmin))
        def margin(width,low,high):
            lateral=np.maximum(0.,radial-self.shoulder-width)
            vertical=np.maximum(np.maximum(0.,z-high),low-z)
            return self.links-np.hypot(lateral,vertical)
        opposite=margin(np.minimum(horizontal,independent),-T*c+L*h,-T*c+L)
        same=margin(independent,-T*c-L,-T*c-L*h)
        weak=margin(independent,-T*c-L,-T*c+L)
        return np.where(c>self.eps,np.maximum(opposite,same),weak)+1.e-10
