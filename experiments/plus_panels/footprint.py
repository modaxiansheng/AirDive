"""Use the raw depth surface before virtual projection can fragment a thin lid."""
import numpy as np
from airdive_v3 import fixtures

def lids(frame):
    xyz,rgb=fixtures._scene(frame)
    z=xyz[...,2]
    for pc,center,extent in fixtures._parts(xyz,(z>.005)&(z<.185),40):
        short,long=sorted(extent[:2])
        if not (.029<short<.056 and .058<long<.103 and long>1.35*short):continue
        h=float(np.quantile(pc[:,2],.99))
        if not .011<h<.04:continue
        cap=pc[pc[:,2]>h-.003,:2]
        if len(cap)<28 or len(cap)<.36*len(pc):continue
        lo,hi=np.quantile(cap,[.01,.99],axis=0)
        size=hi-lo
        if not np.all(size>=.80*extent[:2]):continue
        xy=(lo+hi)*.5
        pixels=(np.abs(xyz[:,:,:2]-xy)<size*.50).all(-1)&(abs(z-h)<.003)
        if pixels.sum()<25: continue
        r,g,b=rgb[:,pixels].mean(axis=1)
        if h<.023 and short<.045:
            label='butter'
        elif b>r*1.12:
            label='cream cheese'
        elif short>=.044 and h>=.023 and r>=b:
            label='chocolate pudding'
        elif r>1.23*b and short<.044 and long<.078:
            label='butter'
        else:continue
        yield dict(name=label,xy=xy,size=size,height=h,support=len(cap))

def update(frame,previous,goals,events):
    found=dict(previous)
    candidates=list(lids(frame))
    for name in sorted(set(goals)&{'cream cheese','butter','chocolate pudding'}):
        options=[item for item in candidates if item['name']==name]
        if len(options)!=1: continue
        old=previous.get(name)
        if old is not None and max(old['size'])>.055 and min(old['size'])>.028:continue
        chosen=options[0]
        events.append(dict(lid=name,support=chosen['support'],xy=chosen['xy'].tolist(),
                            size=chosen['size'].tolist(),height=chosen['height'],replaced=old is not None))
        found[name]=chosen
    return found
