"""Independently cross-check lower cylinder, shoulder, visual source and destination."""
from __future__ import annotations
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import islands,surface559,support
from airdive.geometry import crop
from airdive.planner import PlanningError
from scripts import twin_table as table
need=surface559.need

def shape_gate(p):
    a,b=p.size
    return (.035<a<.09 and b<=1.3*a and 1.65*b<=p.height<=.220 and
            np.linalg.norm(p.cap-p.xy)<.012)

def cylinder(obs,source_box,h,valid,eligible):
    need(source_box is not None,'no source prompt')
    pts,ok=crop(obs.camera,(0,0,1000,1000))
    z=pts[...,2]-obs.table_z
    rows=[]
    for p in table.components(pts,obs.camera.rgb,ok&(z>.07)&(z<.246),obs.table_z):
        if not (shape_gate(p) and valid(p)and eligible(p)):continue
        if np.ptp(p.points[:,2])<.45*p.height:continue
        radius=np.linalg.norm(pts[:,:,:2]-p.xy,axis=2)
        mid=(z>.012)&(z<.070)&ok&(radius<=.65*p.size[1])
        if mid.sum()<24:continue
        shell=radius[mid]
        if np.quantile(shell,.25)<.28*p.size[0]:continue
        if np.ptp(z[mid])<.030:continue
        rows.append(p)
    return h.choose(rows,source_box)

@contextmanager
def recover(events):
    original=islands.source
    select=surface559.select
    def source(h,obs,noun,box,prior,compatible,previous_filter=lambda p: True):
        try:return original(h,obs,noun,box,prior,compatible,previous_filter)
        except PlanningError as e:
            if noun!='bottle'or box is None or prior or str(e)!='no compatible region':raise
        p=cylinder(obs,box,h,compatible,previous_filter)
        events.append(dict(type='raised_candidate',xy=p.xy.tolist(),box=list(p.box)))
        return p
    def destination(obs,r,src,dst,helpers):
        try:return select(obs,r,src,dst,helpers)
        except PlanningError as ex:
            if str(ex)!='grounding uncertain'or r.op!='place'or r.target!='pad' or r.items!=('bottle',):raise
        witness=cylinder(obs,src,helpers,lambda p:helpers.candidate(p,'bottle'),lambda p:True)
        mark={}
        class Proxy:
            def __getattr__(self,attr):return getattr(helpers,attr)
            def choose(self,parts,hint):
                try:return helpers.choose(parts,hint)
                except PlanningError:
                    if hint is not dst or not parts or any(p.height>.016 for p in parts):raise
                    return support.reconcile(obs,parts,hint,mark)
        out,obj,pose=select(obs,r,src,dst,Proxy())
        need(mark and np.linalg.norm(obj.xy-witness.xy)<.012 and abs(obj.height-witness.height)<.012,
             'support correction lacks source agreement')
        events.append(dict(type='destination_confirmed',source=witness.xy.tolist(),evidence=mark))
        out['support_recovery']=mark
        return out,obj,pose
    with patch.object(islands,'source',source),patch.object(surface559,'select',destination):
        yield
