"""RGB-D calibration and robot-centred coordinates. x forward, y left, z up."""
import numpy as np
def rotation(quat):
    x,y,z,w=quat
    c=1-2*(z*z+y*y)
    s=2*(z*w+x*y)
    q=np.hypot(c,s)
    assert .999<q<1.001
    return np.array([[c,-s,0],[s,c,0],[0,0,q]])/q
def cloud(v):
    z=v['depth'];ry,rx=np.indices(z.shape,dtype=float)
    k=v['K'];t=v['T']
    cam=np.stack(((rx-k[0,2])/k[0,0],(ry-k[1,2])/k[1,1],np.ones_like(rx)),-1)*z[...,None]
    world=cam@t[:3,:3].T+t[:3,3]
    offset=np.array([*v['base'][:2],0.])
    return (world-offset)@rotation(v['quat'])
def hand(v):
    return (v['hand']-np.array([*v['base'][:2],0.]))@rotation(v['quat'])
