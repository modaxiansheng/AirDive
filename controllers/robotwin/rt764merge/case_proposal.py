"""Proposals after failed box association. Never bypass visual identity or motion gates."""
from dataclasses import dataclass
import re,numpy as np
from airdive.planner import PlanningError
from scripts import twin_table as table
from scripts import twin_eval as twin
@dataclass
class Request:
    rectangle:tuple
    crop:tuple
    query:str
def need(ok,message):
    if not ok:raise PlanningError(message)
def shape(p,table_z):
    a,b=p.size
    if not (.052<=a<=.075 and .082<=b<=.112 and 1.28<=b/a<=1.8 and .013<=p.height<=.032):return None
    z=table_z+p.height
    surface=p.points[np.abs(p.points[:,2]-z)<=.003]
    if len(surface)<50:return None
    axis=np.array([np.cos(p.yaw),np.sin(p.yaw)])
    xy=(surface[:,:2]-p.xy)@np.column_stack((axis,[-axis[1],axis[0]]))
    uv=(xy/np.r_[b,a]+.5)
    valid=np.all((uv>=0)&(uv<=1),axis=-1)
    bins=np.histogram2d(*uv[valid].T,bins=8,range=[[0,1],[0,1]])[0]
    support=float(np.mean(bins>0))
    residual=float(np.quantile(np.abs(surface[:,2]-np.median(surface[:,2])),.95))
    fair=(support>=.25 and np.count_nonzero(bins.sum(axis=0))>=5 and np.count_nonzero(bins.sum(axis=1))>=5
          and np.linalg.norm(np.median(xy,axis=0))<=.012 and residual<=.002)
    return dict(footprint=support,residual=residual,flat=bool(fair))
def pool(o,ctl):
    parts=table.scene(o,table.Intent('box',None,''))
    for p in parts:
        a,b=p.size
        if not (ctl.complete(p)and len(p.points)>=60 and .031<a<.078 and a*1.18<b<.14 and .012<p.height<.075 and np.ptp(p.points[:,2])<.078):continue
        yield p,shape(p,o.table_z)
def fallback(o,old,reject,ctl):
    need(reject in ('grounding uncertain','no compatible region'),'not a source association error')
    s=' '.join(re.findall(r'[a-z]+',o.instruction.lower()))
    need(re.search(r'\b(playing ?cards|cards)\b',s)and not re.search(r'\b(not|avoid|only if|unless|except|never|instead|neither|do not)\b',s),'unsuitable instruction')
    r=ctl.parse(o.instruction)
    need(r and r.op=='away'and r.items==('box',),'unrecognized move')
    items=[p for p,m in pool(o,ctl)if m and m['flat']]
    need(len(items)==1,'no unique full plate')
    part=items[0]
    need(twin.overlap(part.box,old)<=.22,'ambiguous original request')
    x,y,u,v=part.box;dx=u-x;dy=v-y
    roi=(max(0,x-dx*.6),max(0,y-dy*.6),min(1000,u+dx*.6),min(1000,v+dy*.6))
    return Request(tuple(part.box),roi,'grab the playingcards storage box')
def validate(o,item,answer,ctl,surface):
    # The answer to the local question must itself name a region. Convert to original pixels.
    raw=np.asarray(answer,float)
    need(raw.shape==(4,)and np.isfinite(raw).all()and 0<=raw[0]<raw[2]<=1000 and 0<=raw[1]<raw[3]<=1000,'bad second area')
    x,y,u,v=item.crop
    region=np.r_[x,y,x,y]+raw*np.r_[u-x,v-y,u-x,v-y]/1000.
    need(twin.overlap(region,item.rectangle)>.55,'local semantic mismatch')
    result=surface.select(o,ctl.parse(o.instruction),region,None,ctl)
    need(twin.overlap(result[1].box,item.rectangle)>.90,'target changed')
    return result
