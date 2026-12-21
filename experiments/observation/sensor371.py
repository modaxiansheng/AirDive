"""Image-space interventions. No object mask, state, instance ID or outcome enters the construction."""
import numpy as np
from dataclasses import replace
import sensor367,cheap371
def pair(obs,condition,mask_type):
    assert condition in ('natural','band','off')
    if condition=='natural':return obs,obs,0
    first,_,size=sensor367.pair(obs,'local',mask_type)
    depth=obs.camera.depth
    area=(first.camera.depth==0)&(depth>0)&np.isfinite(depth)
    assert int(area.sum())==size and depth.shape==(384,384)
    xyz,_=sensor367._scene(obs)
    z=xyz[...,2]
    lo,hi=(.205,.220) if mask_type=='natural' else (.064,.086)
    band=area&(z>lo)&(z<hi)
    if condition=='band':
        missing=band
    else:
        y,x=np.nonzero(area)
        block=(y//48*8+x//48)*4+(y%2)*2+x%2
        block=block*2+cheap371.edges(obs.camera.rgb)[y,x].astype(np.int64)
        inside=band[y,x].astype(np.int64)
        # Fixed coordinate permutation; prefer points outside the band, never synthesize depth.
        key=((y*384+x)*2654435761+1013904223)%(2**32)
        order=np.lexsort((key,inside,block))
        ns=np.bincount(block,minlength=512)
        nb=np.bincount(block[inside==1],minlength=512)
        rank=np.arange(len(y))-np.repeat(np.cumsum(ns)-ns,ns)
        use=order[rank<nb[block[order]]]
        missing=np.zeros_like(area);missing[y[use],x[use]]=True
        assert np.array_equal(np.bincount(block[use],minlength=512),nb)
    arr=depth.copy();arr[missing]=0
    return first,replace(obs,camera=replace(obs.camera,depth=arr)),size
