"""Contact checks in base-aligned coordinates on original 256px left shoulder."""
import numpy as np
from types import SimpleNamespace
from depth import rotation,cloud
import roll
def project(v):
    T=v['T'].copy()
    T[:3,3]-=[*v['base'][:2],0.]
    T[:3]=rotation(v['quat']).T@T[:3]
    return SimpleNamespace(depth=v['depth'],K=v['K'],T=T)
def check(v,p,r):
    bank=r['grip']=[]
    # First verified axial sign pair. A roll is eligible only with the same
    # 8 mm nominal clearance and an unobstructed release corridor.
    # Try intermediate 15-degree rolls only after the coarser set fails.
    # Apply the identical two-sided withdrawal and ridge tests to each.
    for choice in (90.,45.,135.,60.,120.,75.,105.,30.,150.):
        report=dict(degrees=choice);bank.append(report)
        angle=float(np.deg2rad(choice))
        try:
            axis=roll.inspect(project(v),p,np.array([1.,0,0]),report,angle)
        except roll.Unverified as exc:
            report['rejection']=str(exc)
            continue
        S=roll.pose(axis,np.arccos(-axis[2]),angle)
        q=cloud(v).reshape(-1,3)-p
        limits=[]
        for V in roll.tool():
            for sign in (-1.,1.):
                body=(V*[sign,sign,1])@S.T
                clear=roll.separation(q,np.vstack([body-.095*axis,body-.185*axis]))
                limits.append(clear*1000)
        report['release_mm']=limits
        if min(limits)>=8.:
            r['choice_deg']=choice
            return axis,angle
        report['rejection']='withdrawal'
    return None,None
