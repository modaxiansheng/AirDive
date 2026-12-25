"""Break a single tie in metric block heights using the tied pair alone.

Retain all checks for square caps, clearance, gripper reach and occlusion.
No image matching, task identifiers, simulator state or annotations.
"""
from __future__ import annotations
import numpy as np

def paired_faces(v,obs,order):
    if len(order)!=3 or set(order)!={'large','medium','small'}:return
    caps=v._cap_parts(obs)
    if len(caps)!=4 or not all(v._square_cap(obs,p)for p in caps):return
    ties=[j for j,(u,t) in enumerate(zip(caps,caps[1:])) if u.height-t.height<.003]
    if len(ties)!=1:return
    j=ties[0]
    stats=[v._material_coverage458(obs,p)for p in caps[j:j+2]]
    if any(q is None for q in stats) or not np.isfinite(stats).all():return
    area,spread=np.asarray(stats).T
    # Reject rather than resolve if the geometric outlier and texture disagree.
    if np.count_nonzero(area<.90)!=1 or max(area)>1.04:return
    outlier=int(np.argmin(area))
    if spread[outlier]<=5*max(1/255.,spread[1-outlier]):return
    keep=[p for i,p in enumerate(caps) if i!=j+outlier]
    if any(u.height-t.height<.003 for u,t in zip(keep,keep[1:])):return
    by_size=dict(zip(('large','medium','small'),keep))
    return [by_size[c]for c in order]

def row_policy(v):
    """Factory to install in an isolated controller instance."""
    base=v._row_parts
    def select(obs,order,first=True):
        try:return base(obs,order,first)
        except v.PlanningError as exc:
            if not first or str(exc)!='three distinct visible square caps required':raise
            choice=paired_faces(v,obs,order)
            if choice is None:raise
            return choice
    return select
