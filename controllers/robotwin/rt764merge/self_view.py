from scipy.spatial import cKDTree
import numpy as np
from airdive.geometry import crop
from airdive.planner import PlanningError

def pointcloud(o):
    xyz,valid=crop(o.camera,(0,0,1000,1000))
    return xyz[valid]

def environment(o):
    return dict(K=o.camera.K,T=o.camera.T,shape=o.camera.depth.shape,
                origins={k:a.xyz for k,a in o.arms.items()},opening={k:a.opening for k,a in o.arms.items()})

def near(cloud,origin):return np.flatnonzero(np.linalg.norm(cloud-origin,axis=1)<.110)

def aligned(obs,base):
    return (all(a.opening>=.94 and abs(a.opening-base['opening'][k])<=.02 and
                np.linalg.norm(a.xyz-base['origins'][k])<=.005 for k,a in obs.arms.items())
            and obs.camera.depth.shape==base['shape'] and np.allclose(obs.camera.K,base['K'],atol=1e-5)
            and np.allclose(obs.camera.T,base['T'],atol=1e-5))

def calibrate(iterable):
    frames=0;base=None;surface={}
    for o in iterable:
        cloud=pointcloud(o)
        if base is None:base=environment(o)
        if not aligned(o,base):raise PlanningError('unregistered camera or wrist home')
        for k,a in o.arms.items():
            local=cloud[near(cloud,a.xyz)]-a.xyz
            if frames==0:surface[k]=local
            elif len(surface[k]):surface[k]=surface[k][cKDTree(local).query(surface[k])[0]<=.001]
        frames+=1
    if frames!=48:raise PlanningError('incomplete development calibration')
    base['surface']=surface
    return base

def remove(o,checked,base,strict=False):
    if not aligned(o,base):raise PlanningError('different starting state')
    paths,cloud=checked
    visible=np.ones(len(cloud),bool);meta={}
    for k,a in o.arms.items():
        which=near(cloud,a.xyz)
        local=cloud[which]-a.xyz
        before=base['surface'][k]
        if not len(before):continue
        if not len(local):raise PlanningError('unverified hand')
        coverage=float(np.mean(cKDTree(local).query(before)[0]<=.004))
        distances=cKDTree(before).query(local)[0]
        fit=float(np.mean(distances<=.004))
        if min(coverage,fit)<.90:raise PlanningError('insufficient shape agreement')
        matched=distances<=(.001 if strict else .004)
        visible[which[matched]]=False
        meta[k]=dict(opening=a.opening,n=len(local),template=len(before),fit=fit,coverage=coverage,matched=int(matched.sum()))
    return (paths,cloud[visible]),meta
