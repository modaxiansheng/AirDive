"""Move the stock shoulder camera with the base, keep the hand clear, then re-read."""
import numpy as np
from depth import rotation,cloud,hand
def ready(frame):
    c=cloud(frame)
    a=c.reshape(-1,3)
    x,y,z=a.T
    upper=(z>1.40)&(z<1.78)&(x>.30)&(x<.95)&(np.abs(y)<.75)
    # Count points in the lateral path of the chassis separately from
    # surfaces beneath the raised hand. The stovetop lies below its sweep.
    swept=((x<.112)&(x>.005)&(z>.65)&(z<1.075))|((x<.295)&(x>.07)&(z>.995)&(z<1.22))
    near=swept&(y<-.10)&(y>-.41)
    rgb=frame['rgb'].reshape(-1,3)
    dark=(np.amax(rgb,axis=1)<57)
    counts=[int((dark&upper).sum()),int(near.sum())]
    if counts[0]>450 and counts[1]>=120:
        # Above the lower chassis use the measured retracted tool corridor.
        # If any points obstruct the new corridor, keep the rejection.
        far=((x>.005)&(x<.112)&(z>.65)&(z<1.075))|((x>.07)&(x<.248)&(z>.995)&(z<1.22))
        counts.append(int((far&(y<-.10)&(y>-.41)).sum()))
        return counts[-1]<12,counts
    return counts[0]>450 and counts[1]<120,counts
def arm(delta):
    p=np.array(delta)
    return dict(zip(('action.end_effector_position','action.end_effector_rotation','action.gripper_close',
                     'action.control_mode','action.base_motion'),(p/max(.055,np.linalg.norm(p)),np.zeros(3),np.ones(1),np.zeros(1),np.zeros(4))))
def base(power):
    a=arm(np.zeros(3))
    a['action.control_mode'][:]=1.
    a['action.base_motion'][1]=power
    return a
def reposition(v,send,grab,remaining,r):
    ok,r['support']=ready(v)
    if not ok:return None,'view does not support lateral motion'
    if remaining<95:return None,'short motion budget'
    p=hand(v)
    if not(.14<p[0]<.36 and abs(p[1])<.15 and 1.19<p[2]<1.40):
        return None,'unverified start'
    # Retract and lower to expose the upper panel. No base command until the hand is inside.
    z=np.array([.178,0.,1.128])
    for t in range(28):
        if np.linalg.norm(p-z)<.035:break
        done,s=send(arm(z-p),'clear view')
        if done:return None,'native end'
        p=hand(s)
    r['cleared']=p
    if not (.10<p[0]<.244 and abs(p[1])<.075 and 1.065<p[2]<1.186):
        return None,'unconfirmed clearance'
    target=.242
    r['shift_goal']=target
    basis=rotation(v['quat'])
    shift=0.;stop=0
    for t in range(65):
        if target-shift<.008 or stop:
            power=0.;stop+=1
        else:power=-float(np.clip((target-shift)*10,.42,.70))
        done,s=send(base(power),'uncover keypad')
        if done:return None,'native end'
        drift=(s['base']-v['base'])@basis;shift=-drift[1]
        r['motion']=drift
        if (np.linalg.norm(drift[[0,2]])>.025 or np.linalg.norm(hand(s)-p)>.049 or
            np.linalg.norm(rotation(s['quat'])-basis)>.09 or not -.014<=shift<=target+.049 or
            (t>=10 and shift<.008)):return None,'unverified travel'
        if stop>=4:break
    if stop<4 or abs(shift-target)>.036:return None,'translation incomplete'
    return grab('panel'),'active view acquired'
def back_view(f,b,rec,send,grab):
    """Move away from a close control panel and verify that it is the same surface."""
    import neutral
    info=rec['distance_check']={}
    pc=cloud(f).reshape(-1,3)
    if not np.isfinite(pc).all():return
    x,y,z=pc.T
    delta=.402-b['front']
    if not .068<delta<.128:return
    rear=(z>.64)&(z<1.4)&(x>-.42-delta)&(x<.115)&(abs(y)<.41)&(abs(y)>.145)
    info.update(guard=int(rear.sum()),goal=delta)
    if rear.any():return
    M=rotation(f['quat'])
    ref=hand(f)
    if not (.12<ref[0]<.22 and abs(ref[1])<.045 and 1.099<ref[2]<1.168):return
    count=0
    measured=0.
    history=[0.]
    for i in range(54):
        cmd=base(0.)
        if delta-measured<.006 or count:count+=1
        else:cmd['action.base_motion'][0]=-float(np.clip(10*(delta-measured),.26,.42))
        done,s=send(cmd,'recover observation distance')
        if done:return
        d=(s['base']-f['base'])@M
        measured=-float(d[0])
        info.update(step=i+1,shift=d)
        if not (-.009<measured<delta+.022 and np.linalg.norm(d[1:])<.012):return
        if np.linalg.norm(rotation(s['quat'])-M)>.041 or np.linalg.norm(hand(s)-ref)>.033:return
        if count>=4:break
        if not count:
            history.append(measured)
            if len(history)>=7 and measured-history[-7]<.0009:
                info['guard_stop']='no progress'
                return
    if count<4 or abs(delta-measured)>.014:return
    w=grab('distant')
    sub=info['repeat']={}
    q,why=neutral.inspect(w,sub)
    info['legend_status']=why
    if why not in ('missing lower legends','neutral legends'):return
    g=sub['planes'][0]
    # Compare both ends of the lower edge in the original base frame.
    errors=[]
    for a in ('left','right'):
        actual=np.r_[g['front'],g[a],g['bottom']]@rotation(w['quat']).T@M+d
        errors.append(actual-[b['front'],b[a],b['bottom']])
    info['corner_errors']=np.array(errors)
    if np.max(np.abs(errors))>.013:return
    if q is None:q=np.array([g['front'],(g['left']+g['right'])/2,g['bottom']+.048])
    n,a=neutral.standoff(w,q,sub)
    if n is None:return
    for key in ('planes','neutral_pair','marks','choice_deg'):
        if key in sub:rec[key]=sub[key]
        else:rec.pop(key,None)
    rec['button']=q
    return w,q,n,a

def run(instruction,v,send,grab,budget):
    if ' '.join(instruction.casefold().strip(' .').split())!='press the start button on the microwave':
        return dict(reason='unrelated instruction')
    rec={}
    f,rec['reason']=reposition(v,send,grab,budget,rec)
    if f is not None:
        rec['frame_shift']=f['T'][:3,3]-v['T'][:3,3]
        from button import bounds
        from footprint import check
        from press import press
        p,rec['reason']=bounds(f,rec)
        if p is None:
            if rec['reason'] not in ('not a unique dark panel','oblique panel','weak text evidence','key not visible','key support'):
                return rec
            import neutral
            rec['initial_rejection']=rec['reason']
            p,rec['reason']=neutral.inspect(f,rec)
            if p is None and rec['reason']=='missing lower legends':
                # A tilted row of raised keys is allowed a distant inspection
                # only. Keep the original contact rejection unchanged.
                b=rec['planes'][0]
                p=np.array([b['front'],(b['left']+b['right'])/2,b['bottom']+.048])
            if p is None:return rec
            rec['inspect_only']=True
            rec['button']=p
            n,a=neutral.standoff(f,p,rec)
            if n is None:
                # Offset by one quarter of the visible panel toward the
                # free side. Inspection only; never move a press target.
                b=rec['planes'][0]
                p=p-np.array([0.,(b['left']-b['right'])/4,0.])
                rec['button']=p
                n,a=neutral.standoff(f,p,rec)
            if n is None and .274<b['front']<.334 and rec.get('reason')=='missing lower legends':
                ret=back_view(f,b,rec,send,grab)
                if ret is None:return dict(rec,reason='distance not verified')
                f,p,n,a=ret
            if n is None:
                # If the first side is blocked by the retracted wrist,
                # the mirror location can offer a clear inspection pose.
                # Neither side identifies the key or authorizes contact.
                width=b['left']-b['right']
                q=p+np.array([0.,width*.5,0.])
                if .08<width<.185 and b['right']+.017<q[1]<b['left']-.017:
                    extra=rec['opposite_inspection']={}
                    n,a=neutral.standoff(f,q,extra)
                    if n is not None:
                        p=q
                        rec['button']=q
                        rec['choice_deg']=extra['choice_deg']
            if n is None:
                rec['reason']='no visual clearance'
                return rec
            rec['reason']=press(f,p,n,a,send,rec,grab,False)
            return rec
        rec['button']=p
        n,a=check(f,p,rec)
        if n is None:
            rec['reason']='no verified roll'
            return rec
        first,other=rec['centers']
        confirmed=first['blue']>6. and other['red']>6. and other['red']>other['blue']
        rec.update(confirmed=confirmed)
        rec['reason']=press(f,p,n,a,send,rec,grab,confirmed)
    return rec
