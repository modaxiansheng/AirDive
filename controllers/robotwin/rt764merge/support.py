"""Resolve a named support only when the destination box contradicts observed height."""
from __future__ import annotations
import re
import numpy as np
from airdive.planner import PlanningError
from airdive.geometry import crop
import surface559 as base
from scripts import twin_eval as twin
need=base.need

def reconcile(obs,mats,box,mark):
    text=' '.join(re.findall('[a-z0-9]+',obs.instruction.lower()))
    need(re.search(r'\b(?:on|onto|to) (?:the )?pad$',text) and text.split().count('pad')==1,
         'support has extra qualifiers')
    need(box is not None and len(box)==4 and all(0<=a<=1000 for a in box) and box[2]>box[0] and box[3]>box[1], 'bad support box')
    need(len(mats)>0,'no observed support')
    mark['all']=len(mats)
    overlap=max(float(twin.overlap(p.box,box))for p in mats)
    mark['best_overlap']=overlap
    need(overlap<=.22,'preserve target ambiguity')
    points,ok=crop(obs.camera,box)
    need(ok.mean()>.67 and ok.sum()>=80,'sparse destination depth')
    z=points[...,2][ok]-obs.table_z
    mark['fraction_high']=float(np.mean(z>.025))
    need(mark['fraction_high']>.50,'no depth contradiction')
    def plausible(p):
        a,b=p.size
        return (.0005<=p.height<.010 and .052<a<=b<.19 and a>=.63*b and
            len(p.points)>=64 and np.ptp(np.asarray(p.color,dtype=float))>35)
    possible=[q for q in mats if plausible(q)]
    mark['possible']=[dict(xy=p.xy.tolist(),height=float(p.height),size=p.size.tolist(),box=list(p.box))for p in possible]
    need(len(possible)==1,'several or no plausible mats')
    return possible[0]

def select(obs,r,src_box,dst_box,helpers):
    if r.op!='place' or r.target!='pad':return base.select(obs,r,src_box,dst_box,helpers)
    class Proxy:
        def __getattr__(self,attr):return getattr(helpers,attr)
        def choose(self,parts,hint):
            try:return helpers.choose(parts,hint)
            except PlanningError:
                if hint is not dst_box or not parts or any(p.height>.016 for p in parts):raise
                return reconcile(obs,parts,hint,mark)
    mark={}
    info,src,pose=base.select(obs,r,src_box,dst_box,Proxy())
    if mark:info['support_recovery']=mark
    return info,src,pose
