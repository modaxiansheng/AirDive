"""Single language-only entry with unchanged established routes and a depth-based rocker press."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import re
import numpy as np
import side
from airdive.planner import PlanningError
from scripts import twin_table as table, twin_eval as twin
from language540 import parse
import semantic

def route(text):
    q=parse(text)
    if q is not None and q.operation=='tool_strike' and q.target=='block':return 'hammer'
    if q is not None and q.operation=='upright':return 'bottle'
    if semantic.is_row(text):return 'row'
    raw=table.intent(text)
    if raw is not None and raw.source=='switch' and not raw.receiver and re.search(r'\bswitch\b',text.lower()):return 'switch'
    return 'original'

def rocker(src,table_z):
    # A raised rocker has a narrow, tilted upper patch inside a wider base.
    pts=np.asarray(src.points)
    if pts.ndim!=2 or pts.shape[1]!=3 or not np.isfinite(pts).all():return
    if not .014<src.height<.095 or min(src.size)<.022 or max(src.size)>.16:return
    if src.height>1.45*src.size[0]:return
    theta=float(src.yaw)
    axes=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    local=(pts[:,:2]-src.xy)@axes.T
    spans=np.asarray(src.size)[::-1]
    region=np.max(abs(local)/spans,axis=1)<.39
    upper=(pts[:,2]>table_z+src.height-.011)&region
    if upper.sum()<24:return
    z=pts[upper,2];xy=local[upper]
    m=np.median(z)
    highest=z>=np.quantile(z,.79)
    low=z<=np.quantile(z,.30)
    if highest.sum()<6 or low.sum()<8 or np.quantile(z,.9)-np.quantile(z,.15)<.002:return
    u=np.median(xy[highest],axis=0);v=np.median(xy[low],axis=0)
    slope=u-v
    if np.linalg.norm(slope)<.005 or np.max(abs(u)/spans)>.34:return
    lateral=int(np.argmax(abs(slope)))
    delta=np.zeros(2)
    delta[lateral]=np.sign(slope[lateral])*np.clip(abs(u[lateral]),.15*spans[lateral],.29*spans[lateral])
    contact=src.xy+delta@axes
    present=np.linalg.norm(pts[:,:2]-contact,axis=1)<.008
    if np.count_nonzero(present&upper)<5:return
    peak=float(np.quantile(pts[present,2],.88)-table_z)
    if peak<src.height-.008:return
    return contact,theta+lateral*np.pi/2,peak,int(upper.sum())

def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    selected=route(obs.instruction)
    events=[]
    if selected!='switch':
        out=side.rollout(env,obs,planner,mode,max_plans,save_frame)
    else:
        original=table.grasp
        press=table.press
        def target(o,role,src,dst,attempt=0):
            arm,point,yaw,pinch=original(o,role,src,dst,attempt)
            if role!='switch':return arm,point,yaw,pinch
            explicit=set(re.findall(r'\b(left|right) arm\b',o.instruction.lower()))
            if len(explicit)>1:raise PlanningError('contradictory switch arm')
            if explicit:arm=next(iter(explicit))
            custom=None if attempt else rocker(src,o.table_z)
            if custom is not None:
                q,angle,height,n=custom
                point=point.copy();point[:2]=q;yaw=angle;pinch=max(.006,height-.017)
                if np.linalg.norm(o.arms[arm].xyz-point)>.60:raise PlanningError('switch out of reach')
            events.append(dict(phase='pose',arm=arm,xyz=point.tolist(),size=src.size.tolist(),height=src.height,
                               xy=src.xy.tolist(),cap=src.cap.tolist(),box=src.box,yaw=float(yaw),pinch=float(pinch),
                               use_rocker=custom is not None,attempt=attempt,
                               upper_points=custom[-1]if custom is not None else None))
            return arm,point,yaw,pinch
        def checked(o,servo,role,src,pose):
            events.append(dict(phase='commit',arm=pose[0],start_step=servo.env.steps))
            return press(o,servo,role,src,pose)
        with patch.object(table,'grasp',target),patch.object(table,'press',checked):
            out=side.rollout(env,obs,planner,mode,max_plans,save_frame)
    out.update(selected547=selected,interface547='language_select',contact547=events,
        unified_sha=sha256(Path(__file__).read_bytes()).hexdigest())
    return out

def main():
    twin.cv2.setNumThreads(1)
    with patch.object(twin.robotwin,'_action',twin.action),patch.object(twin.run,'rollout',rollout):
        twin.run.main()
