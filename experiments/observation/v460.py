"""Frozen single-frame coverage rule. No pairing, global budget or object state."""
import numpy as np
from cheap371 import edges
def route(total,valid,visible):
    assert 0<=valid<=total and visible>=0
    return 'add' if total>0 and 4*valid>=3*total and visible<=460 else 'refit'
def count(camera,table_z,support):
    d=camera.depth
    y,x=np.indices(d.shape)
    rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(camera.K).T
    z=(rays*d[...,None]@camera.T[:3,:3].T+camera.T[:3,3])[...,2]-table_z
    return int((np.isfinite(d)&(d>0)&(z>support+.045)&(z<support+.060)).sum())
def choose(primary,secondary,table_z,support,diag):
    mask=(primary.depth==0)&edges(primary.rgb)
    total=int(mask.sum())
    valid=int(np.count_nonzero(mask&np.isfinite(secondary.depth)&(secondary.depth>0)))
    visible=count(secondary,table_z,support)
    diag.update(edge_total=total,edge_valid=valid,visible=visible)
    return route(total,valid,visible)
