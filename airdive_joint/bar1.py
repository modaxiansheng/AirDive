"""Recover exposed rails against a cabinet face from connected neutral RGB-D bands."""
from itertools import product
import numpy as np
from unittest.mock import patch
from airdive_v3 import fixtures
from . import drawer

def visible(obs):
    xyz,(r,g,b)=fixtures._scene(obs)
    x,y,z=xyz.transpose(2,0,1)
    mask=(abs(r-g)<2)&(abs(g-b)<2)&(r>30)&(r<163)&(abs(x)<.40)&(abs(y)<.45)
    rails=[]
    for level in (.050,.118,.190):
        cloud=xyz[mask&(abs(z-level)<.018)]
        if len(cloud)<80:return
        centers,counts=np.unique(np.rint(cloud[:,1]/.004),return_counts=True)
        options=[]
        for key in centers[np.argsort(-counts)]:
            yy=key*.004
            section=cloud[abs(cloud[:,1]-yy)<.009]
            if len(section)<80:continue
            lo,hi=np.quantile(section,[.03,.97],axis=0)
            dx,dy,dz=hi-lo
            if .063<dx<.102 and .006<dy<.021 and .007<dz<.021:
                center=(lo+hi)/2
                if np.quantile(abs(section[:,0]-center[0]),.25)>.021:continue
                if all(np.linalg.norm(c-center)>.015 for c in options):options.append(center)
        rails.append(options)
    groups=[]
    for front,mid,high in product(*rails):
        ps=np.stack([front,mid,high])
        if np.ptp(ps[:,0])>.009 or abs(mid[1]-high[1])>.013:continue
        distance=front[1]-(mid[1]+high[1])/2
        if not .110<abs(distance)<.224 or distance*mid[1]>=0:continue
        if not np.all((np.diff(ps[:,2])>.052)&(np.diff(ps[:,2])<.087)):continue
        ps[:,2]+=obs.table_z
        groups.append(ps)
    if len(groups)==1:return groups[0]

def recover(o,s,text,events):
    if not all(k in text for k in ('bowl','bottom','drawer','close')):return False
    if len(fixtures.handles(o))==3:return False
    ps=visible(o)
    if ps is None:return False
    events.append(dict(rails=ps.tolist()))
    with patch.object(fixtures,'handles',lambda obs:ps.copy()):
        return drawer.handle(o,s,text,events)
