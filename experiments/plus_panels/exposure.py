"""If absolute colour thresholds fail, use relative chromaticity and brightness."""
import numpy as np
from airdive_v3 import fixtures
from airdive_v3.bowls import _circle
from .v4 import ring as original_ring, burner as original_burner

def ring(frame,reference=None):
    original=original_ring(frame,reference)
    if original is not None:return original
    xyz,(r,g,b)=fixtures._scene(frame)
    z=xyz[...,2]
    mask=(r>1.17*np.maximum(g,b)) & (r>28)&(z>.008)&(z<.025)
    clusters=[xyz0 for xyz0,_,(dx,dy,dz) in fixtures._parts(xyz,mask,45)
               if .073<dx<.17 and .073<dy<.17]
    if len(clusters)!=1:return None
    points=clusters[0][:,:2]
    if reference is not None:
        points=points[np.linalg.norm(points-reference,axis=1)<.14]
    if len(points)<45:return None
    keep=points
    for i in range(3):
        center,radius=_circle(keep)
        keep=points[abs(np.linalg.norm(points-center,axis=1)-radius)<.01]
        if len(keep)<max(45,len(points)/2):return None
    if not .049<radius<.074:return None
    delta=keep-center
    if np.linalg.eigvalsh(delta.T@delta/len(delta))[0]<.00044:return None
    return center,radius

def burner(frame):
    old=original_burner(frame)
    if old is not None:return old
    xyz,rgb=fixtures._scene(frame)
    z=xyz[...,2]
    mask=(z>.02)&(z<.05)&np.all(np.abs(xyz[:,:,:2])<.45,axis=-1)
    if mask.sum()<200:return None
    intensity=np.min(rgb,axis=0)
    threshold=max(42,np.quantile(intensity[mask],.99)*.76)
    matches=[p[:2] for _,p,(dx,dy,_) in fixtures._parts(xyz,mask&(intensity>threshold),100)
             if .12<dx<.24 and .12<dy<.24 and min(dx,dy)>.77*max(dx,dy)]
    if len(matches)==1:return matches[0]
