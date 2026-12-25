"""First row only: enforce the existing common reach margin in the table plane."""
import numpy as np
from scipy.spatial import cKDTree

def row_policy(row, events):
    prior=row._row_layout
    def layout(obs, parts, first=True):
        old=prior(obs,parts,first=first)
        if not first:return old
        wrists=np.asarray([obs.arms[a].xyz[:2]for a in ('left','right')])
        span=float(np.ptp(wrists[:,0]))
        if not np.isfinite(wrists).all() or span<.20:
            raise row.PlanningError('invalid wrist frame')
        limit=.70*span
        def reach(groups):
            return np.linalg.norm(groups[...,None,:]-wrists,axis=-1).max(axis=(-1,-2))
        event={'old':old.tolist(),'old_max':float(reach(old)),'limit':limit,'changed':False}
        events.append(event)
        if reach(old)<=limit:return old
        cloud,valid=row.crop(obs.camera,(0,0,1000,1000))
        above=cloud[...,2]-obs.table_z
        floor=cloud[valid & (np.abs(above)<.0025),:2]
        if len(floor)<75:raise row.PlanningError('no visible table')
        middle=np.quantile(floor,[.04,.96],axis=0).mean(0)
        elevated=cloud[np.isfinite(above)&(above>.010)&(above<.160),:2]
        floor_tree=cKDTree(floor)
        obstacle_tree=cKDTree(elevated) if len(elevated) else None
        sizes=np.array([v.size.max() for v in parts])
        delta=max(.09,float(max(sizes)*1.40))
        samples=np.stack(np.meshgrid([-1,0,1],[-1,0,1]),axis=-1).reshape(-1,2)
        start=np.array([q.xy for q in parts])
        for nx,ny,step in ((5,7,.014),(19,29,.007)):
            centers=np.stack(np.meshgrid(np.arange(-nx,nx+1),np.arange(-ny,ny+1)),axis=-1).reshape(-1,2)*step+middle
            candidates=centers[:,None,:]+np.array([[-delta,0],[0.,0.],[delta,0]])
            keep=reach(candidates)<=limit
            candidates=candidates[keep];centers=centers[keep]
            if not len(candidates):continue
            quad=candidates[:,:,None,:]+samples[None,None,:,:]*.40*sizes[None,:,None,None]
            ok=floor_tree.query(quad)[0].max(axis=(1,2))<.016
            if obstacle_tree is not None:
                ok&=(obstacle_tree.query(candidates)[0]>np.maximum(.043,.77*sizes)).all(axis=1)
            travel=np.linalg.norm(candidates-start,axis=2)
            ok&=(travel.max(axis=1)<.55)
            if not ok.any():continue
            cost=np.linalg.norm(centers-middle,axis=1)+.19*travel.sum(axis=1)
            goals=candidates[np.argmin(np.where(ok,cost,np.inf))]
            event.update(changed=True,new=goals.tolist(),new_max=float(reach(goals)))
            return goals
        event.update(reason='no reachable row')
        raise row.PlanningError('no reachable row on visible support')
    return layout
