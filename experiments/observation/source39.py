"""Correct a lone, incompatible source with a unique same-frame bowl above a visible support.

Use within the frozen controller on its single sensor thread. No camera calls,
dispatch decisions, planner, phase history, scene identity or target positions.
"""
from contextlib import contextmanager
from unittest.mock import patch
import re
import numpy as np
from airdive_v3 import bowls,compound,fixtures

# Same nominal support thickness and bowl height as frozen bowls._select.
# These are physical priors; all centers and actual support heights are measured.
SUPPORT={'stove':.03,'top drawer':.16}
VESSEL=.05

def relation(instruction):
    parsed=bowls._parse(instruction)
    if not parsed or parsed[1]!='plate':return None
    if re.search(r"\b(?:not|never|avoid|instead|except|without|either|or|between|near|beside|adjacent|next|two|other|multiple|second|bottom|middle)\b|n['’]t\b",instruction,re.I):return None
    source=parsed[0]
    if re.match(r'^(?:on|from|off) (?:the |a )?stove\b',source)and 'drawer'not in source:return 'stove'
    if re.match(r'^(?:in|from) (?:the |a )?top drawer\b',source)and 'stove'not in source:return 'top drawer'
    return None

def sectors(delta):
    phi=np.arctan2(delta[:,1],delta[:,0])
    return int(len(np.unique(np.floor((phi+np.pi)*4/np.pi).astype(int)%8)))

def profiles(obs,nominal):
    """Require a round lip, a recessed interior and an annulus of visible material beneath it."""
    xyz,_=fixtures._scene(obs)
    z=xyz[...,2]
    if not np.isfinite(z).any():return []
    result=[]
    for part in compound._parts(obs,nominal+.9*VESSEL,nominal+1.2*VESSEL):
        rim=part.points[part.points[:,2]>=part.h-.002,:2]
        if len(rim)<25:continue
        xy,radius=bowls._circle(rim)
        if not .047<radius<.061:continue
        d=rim-xy
        residual=np.abs(np.linalg.norm(d,axis=1)-radius)
        median,p90=np.quantile(residual,[.50,.90])
        cover=sectors(d)
        if cover<6 or median>.0025 or p90>.005:continue
        delta=xyz[...,:2]-xy
        rho=np.linalg.norm(delta,axis=2)
        center=(rho<.60*radius)&np.isfinite(z)
        if center.sum()<30:continue
        inset=float(part.h-np.median(z[center]))
        if not .007<inset<.055:continue
        if np.count_nonzero(center&(z>part.h+.005))>=8:continue
        surround=(rho>radius)&(rho<1.7*radius)&(np.abs(z-nominal)<.008)
        if surround.sum()<70 or sectors(delta[surround])<3:continue
        height=float(np.median(z[surround]))
        if abs(part.h-height-VESSEL)>.012:continue
        result.append(dict(xy=xy.tolist(),height=float(part.h),radius=float(radius),
               support=height,lip_samples=len(rim),sectors=cover,interior=inset,
               support_samples=int(surround.sum()),support_sectors=sectors(delta[surround]),
               median_mm=float(1000*median),p90_mm=float(1000*p90)))
    return result

def choose(obs,kind,scene,original,lookup):
    if len(scene['bowl'])!=1 or original is None:return original,'existing alternatives or no source'
    if len(scene['plate'])!=1:return original,'plate missing or ambiguous'
    if obs.camera.depth.shape!=(256,256)or not np.isfinite([obs.table_z,*original,*scene['plate'][0]]).all():return original,'unsupported observation'
    nominal=SUPPORT[kind]
    if abs(original[2]-obs.table_z-nominal-VESSEL)<=.035:return original,'compatible source height'
    options=lookup()
    if len(options)!=1:return original,'ambiguous or no support'
    edge=options[0];xy=np.asarray(edge['xy'])
    if any(np.linalg.norm(xy-q[:2])<2*edge['radius']for q in (original,scene['plate'][0])):return original,'overlapping geometry'
    return np.r_[xy,edge['height']+obs.table_z],'unique supported source'

@contextmanager
def enabled(active,events):
    """Patch only the source return inside the stock bowl skill. Keep requests and targets intact."""
    if not active:
        yield
        return
    base=bowls.handle
    original=bowls._select
    def handle(obs,servo,instruction):
        kind=relation(instruction)
        if not kind or instruction!=obs.instruction:return base(obs,servo,instruction)
        evidence=None
        def lookup():
            nonlocal evidence
            if evidence is None:evidence=profiles(obs,SUPPORT[kind])
            return evidence
        def select(scene,source,table_z):
            old=original(scene,source,table_z)
            if source!=bowls._parse(instruction)[0]or table_z!=obs.table_z:return old
            result,reason=choose(obs,kind,scene,old,lookup)
            events.append(dict(relation=kind,source_count=len(scene['bowl']),plate_count=len(scene['plate']),
                proposals=evidence,reason=reason,applied=result is not old,table_z=float(table_z),
                before=old.tolist()if old is not None else None,after=result.tolist()if result is not None else None))
            return result
        with patch.object(bowls,'_select',select):return base(obs,servo,instruction)
    with patch.object(bowls,'handle',handle):yield
