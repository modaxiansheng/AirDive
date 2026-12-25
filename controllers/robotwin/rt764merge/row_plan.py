"""Respect requested transport order by choosing a clear row before the first pick."""
from scipy.spatial import cKDTree
import numpy as np,re

def explicit(obs,row):
    words=obs.instruction.lower()
    names=row._horizontal(words)
    if not names or set(names)!={'red','green','blue'}:return None
    arms=re.findall(r'\b(left|right) arm\b',words)
    if arms and len(arms)!=3:raise row.PlanningError('uncertain arm assignments')
    if not re.search(r'\b(sequentially|sequence|first|begin|then|followed by)\b',words):return None
    return tuple(arms)if arms else (None,)*3

def gap(goals,xy,sizes):
    obstacle=np.linalg.norm(goals[:,:,None,:]-xy[None,None,:,:],axis=-1)
    safe=obstacle-.098-sizes[None,:,None]/np.sqrt(2.)
    return safe[:,(0,0,1),(1,2,2)].min(axis=1)

def choose(row,obs,parts,old):
    cloud,valid=row.crop(obs.camera,(0,0,1000,1000))
    start=np.array([p.xy for p in parts])
    size=np.array([max(p.size) for p in parts])
    heights=cloud[:,:,2]-obs.table_z
    free=cloud[valid&(abs(heights)<.0025),:2]
    elevated=cloud[valid&(heights>.010)&(heights<.16),:2]
    if len(free)<75:raise row.PlanningError('no observed row support')
    high=cKDTree(elevated) if len(elevated)else None
    floor=cKDTree(free)
    center=np.quantile(free,[.04,.96],axis=0).mean(0)
    homes=np.array([q.xyz[:2]for q in obs.arms.values()])
    reach=.7*np.ptp(homes[:,0])
    def solve(candidates):
        d=gap(candidates,start,size)
        dist=np.linalg.norm(candidates[:,:,None,:]-homes[None,None,:,:],axis=-1)
        travel=np.linalg.norm(candidates-start,axis=-1)
        keep=(d>.004)&(travel.max(axis=1)<.55)&(dist.max(axis=(1,2))<=reach)
        group=candidates[keep]
        if len(group)==0:return
        tiles=np.stack(np.meshgrid([-1,0,1],[-1,0,1]),axis=-1).reshape(-1,2)
        samples=group[:,:,None,:]+tiles[None,None,:,:]*.40*size[None,:,None,None]
        ok=floor.query(samples)[0].max(axis=(1,2))<.016
        if high is not None:ok &=(high.query(group)[0]>np.maximum(.043,.77*size)).all(axis=1)
        if not ok.any():return
        cost=np.linalg.norm(group[:,1]-center,axis=1)+.19*travel[keep].sum(axis=1)
        return group[np.argmin(np.where(ok,cost,np.inf))]
    if solve(old[None,:,:])is not None:return old
    step=max(.09,float(max(size)*1.4))
    x,y=np.meshgrid(np.arange(-19,20),np.arange(-29,30))
    candidates=np.stack((x,y),axis=-1).reshape(-1,2)[:,None,:]*.007+center+np.array([[-step,0],[0,0],[step,0]])
    good=solve(candidates)
    if good is None:raise row.PlanningError('no safe commanded order')
    return good
