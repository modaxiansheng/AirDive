"""CPU X5 acceleration for the isolated AirDive evaluation.
Derived from PyRUA-Lean robodojo_kinematics.py, Copyright 2026 PyRUA-Lean Contributors.
Apache-2.0. See LICENSE.pyrualean and NOTICE.pyrualean.
Preserve all seeds, clearance checks, tolerances, and joint limits. Use the known
unit axes directly and compute six 3D cross products without np.cross dispatch.
"""
from contextlib import contextmanager
import math,hashlib
from pathlib import Path
import numpy as np

@contextmanager
def accelerate_x5(kin):
    if hashlib.sha256(Path(kin.__file__).read_bytes()).hexdigest()!='9e12abe28c805e7daeda343a5cf99c865a17276f075b5078e99d61b0db3c5e26':
        raise ValueError("Expected the pinned X5 chain")
    axes=(2,1,1,1,2,0)
    if not np.array_equal(np.eye(3)[list(axes)],kin._AXES):
        raise ValueError('Unknown joint axes')
    orig=kin.frames,kin.jacobian,kin.solve
    def frames(arm,q):
        kin._check_arm(arm)
        if len(q)!=6:raise ValueError('Expected six joints')
        t=kin._BASE_T[arm]
        out=[]
        a=np.eye(4)
        for origin,j,angle in zip(kin._ORIGINS,axes,q):
            theta=float(angle)
            c=math.cos(theta)
            s=math.sin(theta)
            # Keep the exact diagonal calculation of the source.
            a[j,j]=(1.0-c)+c
            k=(j+1)%3
            m=(j+2)%3
            a[k,k]=a[m,m]=c
            a[k,m]=-s
            a[m,k]=s
            t=t@origin@a
            out.append(t)
            a[k,m]=a[m,k]=0.
        return out
    def jacobian(arm,q,offset=0.0):
        chain=frames(arm,q)
        end=chain[-1]
        px,py,pz=end[:3,3]+end[:3,0]*offset
        out=np.empty((6,6))
        for i,(f,j) in enumerate(zip(chain,axes)):
            x,y,z=f[0,j],f[1,j],f[2,j]
            u,v,w=px-f[0,3],py-f[1,3],pz-f[2,3]
            out[0,i]=y*w-z*v
            out[1,i]=z*u-x*w
            out[2,i]=x*v-y*u
            out[3,i],out[4,i],out[5,i]=x,y,z
        return out,end
    def solve(arm,target,seed,**kwargs):
        # The extra "start" seed often matches the current seed on the first command.
        # Keep the ranking order and reuse only exact inputs. IKResult is immutable.
        x=np.asarray(target)
        if x.shape!=(4,4) or x.dtype!=np.float64 or not x.flags.c_contiguous:
            return orig[2](arm,target,seed,**kwargs)
        key=(arm,x.tobytes(),np.asarray(seed,dtype=float).tobytes(),tuple(kwargs.items()))
        if key not in cache:
            if len(cache)>=64:cache.clear()
            cache[key]=orig[2](arm,target,seed,**kwargs)
        return cache[key]
    cache={}
    kin.frames,kin.jacobian,kin.solve=frames,jacobian,solve
    try:
        yield
    finally:
        kin.frames,kin.jacobian,kin.solve=orig
        cache.clear()
