import prepare
"""One bounded transfer from measured head RGB-D, no implicit coordinates."""
import re
import numpy as np
from airdive.geometry import crop
from airdive.planner import PlanningError
from scripts import twin_table as table

def need(cond,why):
    if not cond:raise PlanningError(why)

def parse(text,recipe,control):
    s=control._words(text)
    if len(s)>260 or re.search(r'\b(not|except|other|also|both|or|without|avoid|two|next|rotate|turn|hand over|tilt|flip|pour|sideways|left of|right of|repeat)\b',s):return
    arms=tuple(re.findall(r'\b(left|right) arm\b',s))
    if len(arms)>1 or control.intent(text) is not None:return
    if re.search(r'\b(?:bottle|vial)\b',s) and re.search(r'\bpad\b',s) and re.search(r'\b(?:pick|transfer|lift|grab|place)\b',s):
        if s.count('bottle')==1 and s.count('pad')==1 and re.search(r'\b(?:to|on|onto) (?:the )?pad\b',s):return recipe('place',('bottle',),arms,'pad')
    if 'box'in s and re.search(r'\b(?:playingcards|cards|playing cards)\b',s) and re.search(r'\b(?:outward|further away)\b',s):
        if s.count('box')==1:return recipe('away',('box',),arms)

def planar(pts,table_z,xy,radius,height,center=True):
    # Reliable depth must cover the centre and every direction under the object.
    r=pts[:,:2]-xy
    keep=np.linalg.norm(r,axis=1)<radius
    z=pts[keep,2]-table_z
    if len(z)<64 or np.quantile(abs(z-height),.985)>.005 or z.max()>height+.009:return False
    arc=np.arctan2(r[keep,1],r[keep,0])
    sectors=((arc+np.pi)*4/np.pi).astype(int)%8
    rim=np.linalg.norm(r[keep],axis=1)>.65*radius
    return np.bincount(sectors[rim],minlength=8).min()>=3 and (not center or (~rim).sum()>12)

def waypoints(frame,item,pose,goal,height):
    arm,high,yaw,pinch=pose
    xy=high[:2]
    center=goal+(xy-item.xy)
    clear=frame.table_z+max(.10,pinch+height+.037,pinch+item.height+.025)
    place=np.r_[center,frame.table_z+height+pinch+.005]
    lower=np.r_[xy,frame.table_z+pinch]
    return [high,lower,np.r_[xy,clear],np.r_[center,clear],place,np.r_[center,clear+.012]]

def select(o,r,src_box,dst_box,helpers):
    need(src_box is not None,'missing source model region')
    away=r.op=='away'
    noun=r.items[0]
    items=table.scene(o,table.Intent(noun,'mat'if not away else None,''))
    def valid(p):
        if not away:return helpers.candidate(p,noun)
        a,b=p.size
        return (helpers.complete(p) and len(p.points)>=60 and .031<a<.078 and a*1.18<b<.14
            and .012<p.height<.075 and np.ptp(p.points[:,2])<.078)
    import islands
    src=islands.source(helpers,o,noun,src_box,[p for p in items if valid(p)],valid)
    cloud,ok=crop(o.camera,(0,0,1000,1000))
    p=cloud[ok]
    need(len(p)>128 and np.isfinite(p).all(),'empty world depth')
    base=(o.arms['left'].xyz[:2]+o.arms['right'].xyz[:2])*.5
    radius=float(np.linalg.norm(src.size)/2 if away else max(src.size)/2)+.003
    if not away:
        need(dst_box is not None,'missing pad region')
        mats=[v for v in items if helpers.complete(v) and .0005<=v.height<=.016 and .052<min(v.size) and max(v.size)<.19 and np.linalg.norm(v.xy-src.xy)>.085]
        pad=helpers.choose(mats,dst_box)
        need(min(pad.size)>.86*radius*2,'undersized support')
        destinations=[(pad.xy,pad.height)]
    else:
        axis=o.arms['right'].xyz[:2]-o.arms['left'].xyz[:2]
        need(np.linalg.norm(axis)>.24,'no bimanual direction')
        out=axis/np.linalg.norm(axis)
        signed=float((src.xy-base)@out)
        need(abs(signed)>.055,'outward axis ambiguous')
        out=out*np.sign(signed)
        destinations=[(src.xy+d*out,.0)for d in (.18,.16,.14,.12)]
    _,high,yaw,pinch=table.grasp(o,noun,src,None)
    geometry=None
    if away:
        import os
        if 'RTROOT'not in os.environ:os.environ['RTROOT']=os.environ['ROBOTWIN_ROOT']
        import reach620
        geometry=prepare.geometry()
    candidates=[]
    for dst,height in destinations:
        if not planar(p,o.table_z,dst,radius,height):continue
        delta=dst-src.xy
        t=np.clip((p[:,:2]-src.xy)@delta/max(1e-7,delta@delta),0.,1.)
        dist=np.linalg.norm(p[:,:2]-src.xy-t[:,None]*delta,axis=1)
        occupied=(dist<max(radius+.014,.06))&(np.linalg.norm(p[:,:2]-src.xy,axis=1)>radius+.003)
        if np.any(occupied & (p[:,2]>o.table_z+max(height+.018,.028))):continue
        for arm in r.arms or ('left','right'):
            pose=(arm,high,yaw,pinch)
            way=waypoints(o,src,pose,dst,height)
            try:
                for pt in way:helpers.bind_arm(o,pt,arm)
            except PlanningError:continue
            if away:
                checks=[]
                for pt in way:
                    v=geometry.verify(arm,reach620.Target(pt,yaw))
                    if not (v and v['clear']):break
                    checks.append(float(min(v['margins'])))
                if len(checks)!=len(way):continue
            extent=max(float(np.linalg.norm(pt-o.arms[arm].xyz))for pt in way)
            wrist=abs(float(high[0]-o.arms[arm].xyz[0]))
            candidates.append((-.01*np.linalg.norm(delta),extent+.1*wrist,arm,dst,height,way,pose))
    need(bool(candidates),'no supported clear reachable transfer')
    _,score,arm,dst,height,way,pose=min(candidates,key=lambda e:e[:3])
    details={}
    if away:
        details=dict(direction=out.tolist(),axis_mode='lateral',ik_margins_m=[
            float(min(geometry.verify(arm,reach620.Target(pt,yaw))['margins']))for pt in way])
    return dict(**details,source=src.xy.tolist(),goal=dst.tolist(),height=float(height),arm=arm,
        possible_arms=sorted(set(v[2]for v in candidates)),waypoints=[pt.tolist()for pt in way]),src,pose
