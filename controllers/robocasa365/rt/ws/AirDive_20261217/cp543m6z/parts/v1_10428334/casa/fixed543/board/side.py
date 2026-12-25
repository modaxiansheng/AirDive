"""A bounded, geometry-gated return to a previously visible work surface."""
import numpy as np
from .depth import rotation,cloud,hand
from .pad_geometry import assign,free_return,components
from .newpolicy import execute
def arm(delta):
    p=np.array(delta)
    return dict(zip(('action.end_effector_position','action.end_effector_rotation','action.gripper_close',
                     'action.control_mode','action.base_motion'),(p/max(.055,np.linalg.norm(p)),np.zeros(3),np.zeros(1),np.zeros(1),np.zeros(4))))
def base(power):
    a=arm(np.zeros(3));a['action.control_mode'][:]=1.
    a['action.base_motion'][1]=power;return a
def clear(v,side):
    a=cloud(v).reshape(-1,3);x,y,z=a.T;t=v['table_z']
    if not .8<t<1.05 or not np.isfinite(a).all():return False,{}
    table=(np.abs(z-t)<.012)&(x>.28)&(x<1.0)&(np.abs(y)<.82)
    low=(x<.112)&(x>.005)&(z>.65)&(z<1.075)
    upper=(x<.295)&(x>.07)&(z>.995)&(z<1.22)
    swept=(low|upper)&(side*y>.10)&(side*y<.41)
    exterior=swept&((np.hypot(x,y)>.15)|upper)
    data=dict(count=int(swept.sum()),outer=int(exterior.sum()),table=int(table.sum()))
    if data['count']:data['median']=np.median(a[swept],axis=0)
    return data['count']<120 and not data['outer']and data['table']>450,data
def candidate(text,v,rec):
    if assign(text,v)['reason']!='reach':return None
    boards=[b for b in components(v)if 155<=b['size'][0]<=295 and 260<=b['size'][1]<=415 and 7<=b['Z']<=36 and b['size'][1]/b['size'][0]>1.12]
    if len(boards)!=1:return None
    delta=boards[0]['xyz'][:2]*.001-v['hand'][:2]
    basis=rotation(v['quat'])
    side=float(np.sign(delta@basis[:2,1]))
    if not side or np.linalg.norm(delta)<=.525:return None
    rec['side']=side
    for shift in (.234,.250,.242):
        preview=v['base'][:2]+basis[:2,:2]@np.array([.178,side*shift])
        frame=dict(v,hand=np.r_[preview,1.128])
        prediction=assign(text,frame)
        if prediction['reason']!='ready':return None
    if not free_return(v,prediction)['route']:return None
    return prediction
def match(a,b):
    return bool(np.linalg.norm(a['src']-b['src'])<=15 and
                np.linalg.norm(a['center']-b['center'])<=20 and
                abs(b['plane']-a['plane'])<=5 and abs(a['height']-b['height'])<=5 and
                abs(a['width']-b['width'])<=12 and
                abs(a['long_axis']@b['long_axis'])>.98 and
                abs(np.cos(a['yaw']-b['yaw']))>.94)
def run(text,v,send,move,grab):
    rec={}
    def stop(reason):return dict(reason=reason,side=rec)
    if assign(text,v)['reason']!='reach':return execute(text,v,send)
    first=candidate(text,v,rec)
    if first is None:return stop('no confirmed lateral route')
    rec['preview']=first
    side=rec['side'];p=hand(v)
    ok,rec['original']=clear(v,side)
    if not ok or not (.14<p[0]<.36 and abs(p[1])<.15 and 1.19<p[2]<1.40):return stop('no clearance')
    x,y,z=cloud(v).reshape(-1,3).T
    if np.any((np.abs(y)<.12)&(x>.05)&(x<.326)&(z>1.01)&(z<p[2]-.03)):return stop('arm obstructed')
    pocket=np.array([.178,0.,1.128])
    for _ in range(28):
        if np.linalg.norm(p-pocket)<.035:break
        done,state=move(arm(pocket-p),'park')
        if done:return stop('terminal')
        p=hand(state)
    rec['parked']=p
    if not (.10<p[0]<.244 and abs(p[1])<.075 and 1.065<p[2]<1.186):return stop('tuck stalled')
    parked=grab('parked')
    if parked is None:return stop('camera at tuck')
    ok,rec['near']=clear(parked,side)
    if not ok:return stop('obstacle')
    c,d=rec['original'],rec['near']
    if bool(c['count'])!=bool(d['count'])or(c['count']and np.linalg.norm(c['median']-d['median'])>.015):return stop('uncertain body region')
    basis=rotation(v['quat']);shift=0.;held=0;target=.242
    for step in range(65):
        if target-shift<.008 or held:power=0.;held+=1
        else:power=side*float(np.clip(10*(target-shift),.42,.70))
        done,state=move(base(power),'recenter')
        if done:return stop('terminal')
        drift=(state['base']-v['base'])@basis;shift=side*drift[1]
        rec['motion']=drift
        if (np.linalg.norm(drift[[0,2]])>.025 or np.linalg.norm(hand(state)-p)>.049 or
             np.linalg.norm(rotation(state['quat'])-basis)>.09 or not -.014<=shift<=target+.049 or
             (step>=10 and shift<.008)):return stop('unconfirmed motion')
        if held>=4:break
    if held<4 or abs(shift-target)>.036:return stop('odometry')
    frame=grab('shifted')
    if frame is None:return stop('camera after travel')
    rec['translation']=(frame['T'][:3,3]-parked['T'][:3,3])@basis
    if np.linalg.norm(rec['translation']-drift)>.035 or np.array_equal(frame['rgb'],parked['rgb'])or np.array_equal(frame['depth'],parked['depth']):return stop('static camera')
    current=assign(text,frame)
    rec['after']=current
    if current['reason']!='ready':return stop('no deployment')
    if not match(first,current)or not free_return(frame,current)['route']:return stop('inconsistent geometry')
    return dict(execute(text,frame,send),side=rec)
