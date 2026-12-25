"""Use disconnected observed islands without inventing support behind them."""
from dataclasses import replace
import numpy as np
import bottle540 as bottle
import compose559 as c
from airdive.geometry import crop
from airdive.planner import PlanningError

def bodies(obs,hint):
    if hint is None:return []
    pc,ok=crop(obs.camera,(0,0,1000,1000))
    cam=obs.camera;h,w=ok.shape
    floor=ok&(abs(pc[:,:,2]-obs.table_z)<.004)
    rows=[]
    for p in c.islands.components(obs,hint):
        if p.points is None or c.twin.overlap(p.box,hint)<=.22 or not c.complete(p):continue
        camera=(p.points-cam.T[:3,3])@cam.T[:3,:3]
        pix=camera@cam.K.T
        xx,yy=np.rint(pix[:,:2]/pix[:,2:]).astype(int).T
        if np.min(xx)<0 or np.min(yy)<0 or np.max(xx)>=w or np.max(yy)>=h:continue
        if not np.allclose(pc[yy,xx],p.points,atol=1.e-6,rtol=0.):continue
        mask=floor.copy();mask[yy,xx]=True
        # Invalid outside the island, preserving only the truly observed support.
        masked=replace(obs,camera=replace(cam,depth=np.where(mask,cam.depth,0.)))
        for q in bottle.geometry(masked):
            if c.twin.overlap(q.box,hint)<=.22 or np.linalg.norm(p.xy-q.xy)>.020:continue
            if len(q.observed.nonzero()[0])<.72*len(p.points):continue
            rows.append(q)
    return rows
