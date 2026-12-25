"""Engage the measured slot between the visible leading lip and the lower bar."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from depth import hand,cloud,rotation
import roll
norm=np.linalg.norm
class Stop(Exception):pass

def path(v,d,log):
    x0=d['front'];yy=np.mean(d['y']);h=d['edge_z'];below=d['bar_z']
    if not (.378<x0<.490 and .172<d["body"]-x0<.298):return
    if not -.022<d['bar_x']-x0<.025:return
    pts=cloud(v).reshape(-1,3)
    x,y,z=pts.T
    if not np.isfinite(pts).all():return
    # Stay within the observed bar and move the wrist away from a folded
    # posture directly in front of the first arm joint.
    center=float(d['y'][1]-.085 if yy>=0 else d['y'][0]+.085)
    if abs(center)>.272:return
    if min(center-d['y'][0],d['y'][1]-center)<.077:return
    strip=(abs(y-center)<.050)&(abs(x-x0)<.033)
    top=strip&(abs(z-h)<.008);bar=strip&(z<=below+.002)&(z>below-.020)
    log.update(top_pixels=int(top.sum()),lower_pixels=int(bar.sum()))
    plain=bool(d.get('plain'))
    if min(top.sum(),99 if plain else bar.sum())<16:return
    if min(np.ptp(y[top]),9. if plain else np.ptp(y[bar]))<.08:return
    mid=(below+h-.006)*.5
    if np.any(strip&(x<x0+.015)&(abs(z-mid)<.011)):return
    M=roll.pose(np.r_[1.,0.,0.],np.pi/2,0.)
    band=(z>mid-.12)&(x>.15)&(abs(y-center)<.22)&(z<1.24)
    if band.sum()<400:return
    P=pts[band];H,F=roll.tool();best=None
    # Same clearances for all. The middle of the slot first, then a few millimetres up, down or less deep.
    for depth,dz in((.009,0.),(.009,.002),(.009,-.002),(.009,.004),(.009,-.004),(.006,0.),(.006,.002),(.006,-.002),(.006,.004),(.006,-.004)):
        slot=np.r_[x0+depth,center,mid+dz]
        prepare=np.r_[x0-.043,center,1.134]
        enter=np.r_[x0-.043,center,mid+dz]
        gaps=[[roll.separation(P,np.vstack((V@M.T+a,V@M.T+b))) for V in (H,F)]
               for a,b in [(prepare,enter),(enter,slot)]]
        if min(gaps[0])<.015 or gaps[1][0]<.006 or gaps[1][1]<.003:
            log.setdefault('refused',[]).append([depth,dz,*[round(float(q),4)for g in gaps for q in g]]);continue
        break
    else:return
    log.update(gaps=gaps,slot=slot)
    wrist=enter-.2035*M[:,2]-np.r_[0.,0.,v['base'][2]+.333]
    gap=np.hypot(wrist[0],abs(wrist[1])-.088)
    log['fold_margin']=float(gap)
    if gap<.195:return
    return prepare,enter,slot

def theta_now(s,r):
    if 'pivot' not in r:return 0.
    e=hand(s)-r['pivot'];return float(np.arctan2(e[2],max(1e-6,-e[0]))) if e[0]<0 else np.pi/2

def raise_lip(v,send,grab,r):
    d=r['repeat'];s=v
    targets=path(v,d,r)
    if not targets:return dict(r,reason='no verified slot')
    prepare,enter,slot=targets
    stages=r['stages']=[]
    base=rotation(v['quat'])
    def go(name,goal,pitch,n,tol,ang,cap):
        nonlocal s
        rec=dict(stage=name,goal=goal,pitch=pitch);stages.append(rec)
        pose=R.from_matrix(roll.pose(np.r_[1.,0.,0.],pitch,0.))
        history=[];prior=None
        for j in range(n+1):
            e=goal-hand(s);dist=norm(e)
            turn=(pose*(R.from_quat(s['rot'])*R.from_euler('z',-np.pi/2)).inv()).as_rotvec()
            a=norm(turn);p=hand(s);width=float(s['opening']*.08)
            rec.update(n=j,pose=p,residual=dist,angle=a,width=width)
            if (norm(s['base']-v['base'])>.022 or norm(rotation(s['quat'])-base)>.045
                or not(.169<p[0]<.71 and abs(p[1])<.32 and d['table']+.022<p[2]<1.371)):raise Stop('guard')
            if width>.004:raise Stop('load')
            if dist<tol and a<ang:return
            history.append(dist+.067*a)
            if j==n or (j>=19 and min(history[-6:])>min(history[-16:-6])-.0006):raise Stop('blocked '+name)
            if name=='insert' and (abs(e[2])>.004 or a>.04):raise Stop('lost height')
            if name in ('lift','raise') and j>5 and dist>.020:raise Stop('lost edge')
            cmd=e
            if name=='insert':
                # Advance one short look-ahead at a time. Do not divide the
                # lateral/height error by the entire remaining stroke.
                cmd=e.copy()
                cmd[0]=np.clip(cmd[0],-.004,.0062)
                if prior is not None:
                    cmd[1:]-=2.2*(p-prior)[1:]
                prior=p.copy()
            if name=='lower':
                # Damp lateral overshoot before the bar, without widening
                # the final acceptance band at its entrance.
                if prior is not None:
                    cmd=e-1.8*(p-prior)
                prior=p.copy()
            done,s=send(dict(zip(('action.end_effector_position','action.end_effector_rotation','action.gripper_close',
                'action.control_mode','action.base_motion'),(cmd/max(.043,norm(cmd)/cap),turn/max(.401,a/.32),np.ones(1),np.zeros(1),np.zeros(4)))),name)
            if done:raise Stop('native end')
    def press(why):
        nonlocal s
        for j in range(60):
            done,s=send({'action.end_effector_position':np.r_[.45,0.,0.],'action.end_effector_rotation':np.zeros(3),
                'action.gripper_close':np.ones(1),'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)},'press')
            if done:return dict(r,reason='native end')
            if hand(s)[0]>d['body']+.03 or norm(s['base']-v['base'])>.03:break
        return dict(r,reason='pressed after '+why)
    try:
        high=prepare.copy();high[2]=1.181
        go('reach side',high,1.055,74,.016,.107,.65)
        go('prepare',prepare,np.pi/2,68,.009,.062,.66)
        go('lower',enter,np.pi/2,71,.0027,.025,.32)
        go('insert',slot,np.pi/2,69,.0025,.032,.216)
        pivot=np.r_[d['body'],slot[1],d['edge_z']-.012]
        r['pivot']=pivot
        for a in np.arange(.044,.441,.044):
            pt=pivot+R.from_rotvec([0.,a,0.]).apply(slot-pivot)
            go('lift',pt,np.pi/2-a,22,.005,.057,.234)
        import contact
        current=grab('raised')
        verified=contact.estimate(v,current,r)
        if not verified:return dict(r,reason='raise verification failed')
        x0,z0,theta,radius,slip=verified
        # Keep a short arc in front of the fingertip. Do not ask the arm to
        # cross the face or approach a straight-elbow configuration.
        limit=min(np.pi/2-slip,1.513)
        r['limit']=limit
        for a in np.linspace(theta,limit,18)[1:]:
            rr=radius-.011*(a-theta)/(limit-theta)
            target=np.r_[x0-rr*np.cos(a),slot[1],z0+rr*np.sin(a)]
            pitch=max(.312,np.pi/2-.44-(a-theta))
            M=roll.pose(np.r_[1.,0.,0.],pitch,0.)
            wrist=target-.204*M[:,2]-np.r_[0.,0.,v['base'][2]+.333]
            if norm(wrist)>.747 or target[0]>d['body']-.014:raise Stop('reach limit')
            go('raise',target,pitch,22,.007,.065,.53)
        # Require an upright handle distinct from the stationary wall, at
        # the expected height and on the visible side of the hand.
        upright=grab('upright')
        x,y,z=cloud(upright).transpose(2,0,1)
        center=np.mean(d['y'])
        away=center-np.sign(slot[1]-center)*.074
        bar=(abs(y-away)<.057)&(z>target[2]-.044)&(z<target[2]+.008)&(x>d['body']-.096)&(x<d['body']-.029)
        r['top_support']=int(bar.sum())
        if bar.sum()<10 or np.ptp(y[bar])<.044 or np.ptp(x[bar])>.017:
            return dict(r,reason='upright handle not verified')
        final=target.copy()
        final[0]=min(d['body']-.016,final[0]+.004)
        front=np.vstack(roll.tool())@M.T+final
        r['front_reserve']=float(d['body']-front[:,0].max())
        if r['front_reserve']<.005 or norm(final-hand(s))>.014:raise Stop('finish limit')
        go('seat',final,pitch,23,.0016,.033,.139)
        return press('seated')
    except Stop as exc:
        # Nearly upright already: the last degrees are a push from the front, not a lift.
        if str(exc)in('blocked seat','blocked raise') and np.sin(theta_now(s,r))>.93:return press(str(exc))
        return dict(r,reason=str(exc))
