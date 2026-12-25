"""Two independent roles sharing one table-top support, calibrated offline preview only."""
import re
from dataclasses import dataclass
import cv2
import numpy as np
from airdive.geometry import crop
from airdive.language import roles
from airdive.api import Target
from airdive.planner import PlanningError
from scripts.twin_eval import overlap
from paired_io import Synchronous
from paired import HANDS,need,calibration
import self_view

def instructions(text):
    s=' '.join(re.findall('[a-z]+',text.lower()))
    if len(s)>270 or re.search(r'\b(not|no|without|never|avoid|except|or|another|only|left|right|one|reverse|separately|sequentially|first|before|after|swap|instead|while|else|into|under|either|without|shelf|trays)\b',s):return
    if not re.search(r'\b(pick|move|grab|take|lift)\b',s):return
    if not re.search(r'\b(place|put|set|move|setting)\b',s):return
    if not re.search(r'\b(on|onto|to) (?:[a-z]+ ){0,8}tray\b',s):return
    item=re.findall(r'\b(hamburg|hamburger|burger|fries|tray)\b',s)
    if len(item)!=3 or item[-1]!='tray' or item[:2].count('fries')!=1:return
    if re.search(r'\b(cups?|bottles?|pepper|plates?|bread|baskets?|bowls?|phone|can|roll|hammer|lift the tray|hold the tray)\b',s):return
    sources=['fries packet' if x=='fries'else 'hamburger'for x in item[:2]]
    requests=[]
    for name in sources:
        q='pick up the '+name+' and place it on the tray'
        if roles(q)!=('pick',['the '+name,'the tray']):return
        requests.append(q)
    return tuple(requests)

@dataclass
class Patch:
    box:tuple
    xy:np.ndarray
    angle:float
    width:float
    length:float
    top:float
    mask:np.ndarray

def components(view):
    c=view.camera
    need(c.depth is not None and c.rgb.dtype==np.uint8 and c.rgb.shape==(*c.depth.shape,3),'no aligned RGB-D')
    need(c.K.shape==(3,3) and c.T.shape==(4,4)and np.isfinite(c.K).all() and np.isfinite(c.T).all()
         and c.K[0,0]>0 and c.K[1,1]>0 and abs(np.linalg.det(c.T[:3,:3])-1)<1e-3,'untrusted calibration')
    cloud,ok=crop(c,(0,0,1000,1000));z=cloud[...,2]-view.table_z
    count,ids,stats,_=cv2.connectedComponentsWithStats((ok&(z>.0025)&(z<.210)).astype(np.uint8))
    H,W=z.shape
    parts=[]
    for k in range(1,count):
        u,v,w,h,n=stats[k]
        if n<100 or min(u,v,W-u-w,H-v-h)<2:continue
        keep=ids==k;pts=cloud[keep]
        xy,extent,yaw=cv2.minAreaRect(pts[:,:2].astype('float32'))
        a,b=sorted(extent)
        if a<.018 or b>.48:continue
        box=tuple(np.array([u,v,u+w,v+h])*1000./[W,H,W,H])
        theta=np.deg2rad(yaw)-(np.pi/2 if extent[0]<extent[1]else 0.)
        theta=(theta+np.pi/2)%np.pi-np.pi/2
        parts.append(Patch(box,np.array(xy),float(theta),a,b,float(np.quantile(z[keep],.99)),keep))
    return parts,cloud,ok

def infer(view,replies,offset=0.):
    queries=instructions(view.instruction)
    need(queries is not None and len(replies)==2,'two complete roles required')
    src=[];dest=[]
    for q,r in zip(queries,replies):
        need(r['query']==q and r.get('action')=='pick','missing pickup relation')
        for group,key in [(src,'source'),(dest,'destination')]:
            box=r.get(key)
            need(box is not None and len(box)==4 and np.isfinite(box).all(),'invalid source or tray')
            a,b,c,d=box
            need(0<=a<c<=1000 and 0<=b<d<=1000,'invalid box')
            group.append(tuple(box))
    need(overlap(*dest)>.60 and overlap(*src)<.025,'role disagreement')
    need(all(overlap(a,b)<.08 for a in src for b in dest),'source used as receiving tray')
    parts,cloud,ok=components(view)
    chosen=[]
    for box in src:
        good=[p for p in parts if overlap(p.box,box)>.35 and .025<p.width<.076
            and p.width<=p.length<.108 and .018<p.top<.092]
        need(len(good)==1,'missing or ambiguous food package')
        chosen.append(good[0])
    need(chosen[0] is not chosen[1],'one object for two names')
    trays=[p for p in parts if min(overlap(p.box,b)for b in dest)>.55 and
        .135<p.width<.32 and .20<p.length<.42 and 1.20*p.width<p.length and .003<p.top<.066]
    need(len(trays)==1,'unverified receiving surface')
    tray=trays[0]
    axis=np.array([np.cos(tray.angle),np.sin(tray.angle)])
    hand_axis=view.arms['right'].xyz[:2]-view.arms['left'].xyz[:2];norm=np.linalg.norm(hand_axis)
    need(norm>.24 and abs(axis@hand_axis)>.90*norm,'tray does not span both arms')
    if axis@hand_axis<0:axis=-axis
    ordered=sorted(chosen,key=lambda x:x.xy@axis)
    targets=[];angles=[];contacts=[]
    z=cloud[:,:,2]-view.table_z
    for sign,item in zip((-1,1),ordered):
        need((item.xy-tray.xy)@axis*sign>tray.length*.5+item.width*.5,'source not on free side of tray')
        target=tray.xy+axis*sign*(tray.length*.25+offset)
        radius=.5*np.hypot(item.length,item.width)+.009
        need(min(tray.length*.25-offset,tray.width*.5)>radius,'support too narrow')
        rel=cloud[:,:,:2]-target
        local=ok&(np.linalg.norm(rel,axis=2)<radius)
        need(local.sum()>=60 and tray.mask[local].mean()>.96 and np.ptp(np.quantile(z[local],[.01,.99]))<.004,'blocked or nonplanar support')
        floor=float(np.median(z[local]))
        azimuth=np.arctan2(rel[local,1],rel[local,0])
        groups=(np.floor(azimuth*8/np.pi).astype(int))%16
        need(all(np.max(np.linalg.norm(rel[local][groups==j],axis=1),initial=0)>.90*radius for j in range(16)),'unseen edge of support')
        pinch=max(.010,.48*item.top)
        contacts.append(np.r_[item.xy,view.table_z+pinch])
        targets.append(np.r_[target,view.table_z+floor+pinch+.004])
        angles.append(item.angle)
    other=cloud[ok&~(tray.mask|ordered[0].mask|ordered[1].mask)&(z>.009)]
    if any(len(self_view.near(other,a.xyz))for a in view.arms.values()):
        (_,other),_=self_view.remove(view,(None,other),calibration(),strict=True)
    return ordered,np.array(contacts),np.array(targets),angles,tray,other

def preview(view,replies,geometry):
    from reach620 import Target as Probe
    from estimate import envelope
    packages,src,dst,yaw,tray,other=infer(view,replies)
    safe_height=view.table_z+max(.11,tray.top+max(p.top for p in packages)+.052)
    axis=dst[1,:2]-dst[0,:2]
    axis=axis/np.linalg.norm(axis)
    reserve=tray.length*.25-max(.5*np.hypot(p.width,p.length)+.009 for p in packages)-.001
    confirmed=False
    for shift in np.arange(0.,reserve,.002):
        trial=dst.copy()
        trial[:,:2]+=np.stack([-axis,axis])*shift
        upper=trial.copy()
        upper[:,2]=safe_height
        if min(envelope(geometry.models,yaw,upper,trial))>.022:
            if shift>0:
                packages,src,dst,yaw,tray,other=infer(view,replies,offset=shift)
            confirmed=True
            break
    need(confirmed,'two distal tools violate supported opening')
    rest=np.stack([view.arms[h].xyz for h in HANDS])
    need(all(.94<=view.arms[h].opening<=1 for h in HANDS),'hands not available')
    floor=view.table_z
    safe=max(.11,tray.top+max(p.top for p in packages)+.052)
    above=src.copy();above[:,2]=floor+safe
    over=dst.copy();over[:,2]=floor+safe
    goals=[('approach',above,1.,1),('lower',src,1.,1),('grasp',src,0.,3),
           ('lift',above,0.,1),('carry',over,0.,1),('place',dst,0.,1),
           ('release',dst,1.,2),('retreat',over,1.,1)]
    prev=rest;steps=[];marg=[]
    for phase,pair,opening,dwell in goals:
        count=max(1,int(np.ceil(np.linalg.norm(pair-prev,axis=1).max()/.108)))
        if phase in ('place','retreat') and np.linalg.norm(pair-prev,axis=1).max()/count>.054:
            count*=2
        for i in range(count):
            y=prev+(pair-prev)*(i+1)/count;x=prev+(pair-prev)*i/count
            need(y[1,0]-y[0,0]>.120,'crossing paths')
            need(min(envelope(geometry.models,yaw,x,y))>.022,'camera or fingers sweep near the other tool')
            for j,hand in enumerate(HANDS):
                g=geometry.verify(hand,Probe(y[j],yaw[j]))
                need(g and g['clear'],'unreachable '+hand+' '+phase)
                marg.append(float(min(g['margins'])))
                if not len(other):continue
                delta=y[j]-x[j]
                t=np.clip((other[:,:2]-x[j,:2])@delta[:2]/max(1.e-8,delta[:2]@delta[:2]),0.,1.)
                projection=x[j]+t[:,None]*delta
                low=np.minimum(x[j,2],projection[:,2]) if phase=='lower' else projection[:,2]
                if phase in ('lower','place'):low=np.minimum(low,y[j,2])
                near=np.linalg.norm(other[:,:2]-projection[:,:2],axis=1)<max(.070,.5*np.hypot(packages[j].width,packages[j].length)+.012)
                need(not np.any(near&(other[:,2]>low-.045)),'observed path obstruction')
            steps.append((phase,y,opening,dwell if i==count-1 else 1))
        prev=pair
    return steps,yaw,min(marg)

def commands(path,yaw,budget,initial):
    remaining=budget
    baseline=None
    state=initial
    need(sum(x[3] for x in path)<=remaining,'low action budget')
    for stage,pair,opening,dwell in path:
        prev=None
        for k in range(dwell):
            need(remaining>0,'budget exhausted')
            current=np.stack([state[h].xyz for h in HANDS])
            need(np.max(np.linalg.norm(current-pair,axis=1))<.145,'step saturates adapter')
            cmd=Synchronous(tuple(Target(hand,xyz,opening,float(y)) for hand,xyz,y in zip(HANDS,pair,yaw)))
            state=yield stage,cmd
            remaining-=1
            if state is None:return
            tips=np.stack([state[h].xyz for h in HANDS])
            width=np.array([state[h].opening for h in HANDS])
            need(np.isfinite(tips).all()and np.isfinite(width).all() and np.all((width>=0)&(width<=1)),'unmeasured pair')
            need(np.max(np.linalg.norm(tips-pair,axis=1))<.010,'stalled arm')
            if stage=='grasp':
                if k==dwell-1:
                    need(prev is not None and np.all((width>.045)&(width<.95)) and
                         np.max(abs(prev-width))<.035,'unconfirmed grip')
                    baseline=width
                prev=width
            elif not opening:
                need(baseline is not None and np.max(abs(width-baseline))<.055 and
                     np.all((width>.045)&(width<.95)),'loss of grip')
            elif k==dwell-1:
                need(np.all(width>.935),'unfinished release')
