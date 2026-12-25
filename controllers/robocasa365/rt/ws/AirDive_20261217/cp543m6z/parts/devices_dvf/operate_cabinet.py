"""Upper cabinet. Acquire paired vertical bars, close fingers, follow a bounded arc."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from depth import hand,rotation
import roll,rail
class Stop(Exception):pass
def run(instruction,v,send,grab,budget):
    text=instruction.casefold().strip(' .')
    if text not in ('open the cabinet door','open the cabinet doors'):return dict(reason='instruction')
    single=text=='open the cabinet door'
    steps=[];r=dict(stages=steps)
    # Count the actual calls including trim alignment. Do not consult hinge state.
    calls=0
    original_send=send
    def send(cmd,stage):
        nonlocal calls
        calls+=1
        return original_send(cmd,stage)
    clear_fast=False
    initial=v
    b=rail.one(v,r) if single else rail.fit(v,r)
    glass=False
    if single and not b:
        b=rail.framed(v,r)
        if not b:return dict(r,reason='unverified single rail or edge')
        glass=True
    if single:
        log=r['stand']={}
        shift=rail.stand_back(v,b[1]['sign'],r['plane'],log)
        if not glass and shift is None and b[1]['sign']<0 and b[0]['y']>.279:
            away=rail.across(v,b[0],b[0]['y']-.070,log,receding=True)
            if away is not None:shift=away
        if glass and b[0]['y']<-.18:
            shift=rail.center(v,b[0],log,-1.)
            if shift is None:return dict(r,reason='no lateral clearance')
        if shift is not None:
            shifted=rail.reacquire(v,send,grab,log,shift)
            if shifted is None:return dict(r,reason='rear adjustment interrupted')
            import inside
            _,base,U=inside.project(shifted,v)
            new=dict(stages=steps,first_view=r)
            pair=rail.framed(shifted,new,b[0]) if glass else rail.one(shifted,new)
            if not pair or b[1]['sign']!=pair[1]['sign']:return dict(new,reason='shifted edge missing')
            a,m=b[0],pair[0]
            delta=np.r_[m['x'],m['y'],m['z']]@U+base-np.r_[a['x'],a['y'],a['z']]
            new['displacement']=delta
            if np.linalg.norm(delta[:2])>.010 or abs(delta[2])>.029:return dict(new,reason='shifted stem mismatch')
            v=shifted;r=new;b=pair
    if b and not single and b[0]['y']>-.029:
        old=r;log=old['lateral']={}
        shift=rail.center(v,b[0],log)
        if shift is not None:
            shifted=rail.reacquire(v,send,grab,log,shift)
            if shifted is None:return dict(old,reason='centering interrupted')
            import inside
            _,base,U=inside.project(shifted,v)
            new=dict(stages=steps,first_view=old)
            pair=rail.fit(shifted,new)
            if pair is None:
                pair=rail.confirm_stems(v,shifted,new)
            if pair is None:pair=rail.clipped(b,v,shifted,new)
            if not pair:return dict(new,reason='pair lost after centering')
            for a,m in zip(b,pair):
                delta=np.r_[m['x'],m['y'],m['z']]@U+base-np.r_[a['x'],a['y'],a['z']]
                if np.linalg.norm(delta[:2])>.010 or abs(delta[2])>.035:return dict(new,reason='centering mismatch')
            v=shifted;r=new;b=pair
    if not b:
        old=r;log=old['reposition']={}
        shifted=rail.reacquire(v,send,grab,log)
        if shifted is None:return dict(old,reason='no safe second view')
        before=v
        v=shifted;r=dict(stages=steps,first_view=old)
        b=rail.fit(v,r)
        if not b:b=rail.confirm_stems(before,v,r)
        if not b:return dict(r,reason='unresolved after shift')
    s=v
    left,right=b
    anchor=v
    if not (.18<hand(s)[0]<.30 and 1.21<hand(s)[2]<1.36 and abs(hand(s)[1])<.10):return dict(r,reason='unverified initial hand')
    def move(name,goal,pitch,yaw,close,n,tol,ang_tol,hold=0,spin=0.):
        nonlocal s
        axis=np.r_[np.cos(yaw),np.sin(yaw),0.]
        a=R.from_matrix(roll.pose(axis,pitch,spin))
        log=dict(name=name,goal=goal,pitch=pitch,yaw=yaw)
        steps.append(log)
        for j in range(n+1):
            p=hand(s);delta=goal-p
            rot=R.from_quat(s['rot'])*R.from_euler('z',-np.pi/2)
            rv=(a*rot.inv()).as_rotvec()
            d=float(np.linalg.norm(delta));angle=float(np.linalg.norm(rv));aperture=float(s['opening']*.08)
            log.update(used=j,hand=p,error=d,angle=angle,aperture=aperture)
            if not (.122<p[0]<.54 and abs(p[1])<.41 and 1.17<p[2]<1.743):raise Stop('workspace')
            if np.linalg.norm((s['base']-anchor['base'])[:2])>.027 or np.linalg.norm(rotation(s['quat'])-rotation(anchor['quat']))>.056:raise Stop('pose')
            if name=='pull'and not .0055<aperture<.043:raise Stop('lost rail')
            if spin and aperture>.005:raise Stop('loaded during pass')
            if d<tol and angle<ang_tol and j>=hold:return
            # Behind the door the wrist may lag in rotation while the position is reached. The next waypoint keeps correcting it.
            if name in('enter','cross','behind','push') and d<tol and angle<.22 and j>=10:log['lag']=angle;return
            if j==n:raise Stop('unreached '+name)
            e=delta/max(.055,d)
            if name in ('insert','pinch','pull','enter','cross','behind','push'):e=delta/max(.047,d/(.35 if accelerated or name in('insert','pinch','pull') else .60))
            if name=='push' or (accelerated and name in ('enter','cross','behind')):
                e=delta/max(.033,d/.48)if accelerated else delta/max(.030,d/.85)     # on the right the arm is folded: a fast crossing twists the elbow and it locks
            if clear_fast and name in ('enter','cross','behind') and angle<.056:
                e=delta/max(.027,d/.75)
            cmd={'action.end_effector_position':e,'action.end_effector_rotation':rv/max(.42,angle/(.34 if accelerated or name in('align','face','insert','pinch','pull','unclamp','withdraw') else .60)),
                 'action.gripper_close':np.array([float(close)]),'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)}
            terminal,s=send(cmd,name)
            if terminal:raise Stop('native end')
    accelerated=False
    def swing(v,h,other,sign,r,prefix):
        nonlocal s,anchor,clear_fast
        x,y,z=h['target_x'],h['y'],h['z']
        if not (.34<x<.51 and abs(y)<.31 and 1.49<z<1.684):raise Stop('unsupported height')
        pitch=np.pi/2
        move('elevate',np.array([.245,y,1.43]),.94,0.,True,56,.026,.22)
        move('align',np.array([x-.112,y,z]),pitch,0.,False,62,.010,.057)
        if s['opening']<.918:raise Stop('not open')
        move('face',np.array([x-.047,y,z]),pitch,0.,False,28,.005,.043)
        g=np.array([x,y,z])
        move('insert',g,pitch,0.,False,37,.004,.041)
        move('pinch',g,pitch,0.,True,25,.009,.052,14)
        if not .006<.08*s['opening']<.043:raise Stop('no purchase')
        for angle in np.arange(.035,.316,.035):
            ca,sa=np.cos(angle),np.sin(angle)
            d=np.r_[-.411*sa+.019*(1-ca),sign*(.411*(1-ca)+.019*sa),0.]
            move('pull',g+d,pitch,-sign*angle,True,15,.008,.065)
        import arc
        leaf='left' if sign>0 else 'right'
        s,why=arc.travel(grab(prefix+'panel'),h,sign,r,send,grab,v,leaf)
        if why!='first swing':raise Stop(why)
        a=r[leaf]['targets'][-1]['theta'];anchor=s;P=hand(s)
        move('unclamp',P,pitch,-sign*a,False,26,.008,.035,14)
        if s['opening']<.90:raise Stop('release blocked')
        axis=np.r_[np.cos(a),-sign*np.sin(a),0.]
        move('withdraw',P-.066*axis,pitch,-sign*a,False,27,.009,.057)
        if s['opening']<.90:raise Stop('rail not cleared')
        move('secure',hand(s),pitch,-sign*a,True,23,.009,.05,17)
        if s['opening']*.08>.004:raise Stop('fingers obstructed')
        # Withdraw the mobile base from the worktop before crossing behind a door.
        ref=hand(s);M=rotation(v['quat']);stop=0;shift=0.
        setback=.217 if sign>0 else float(np.clip(.638-r['plane'],.151,.217))
        centered=sign>0 and 'lateral' in r.get('first_view',{})
        if centered:setback=float(np.clip(.640-r['plane'],.185,.217))
        r['setback']=setback
        for j in range(48):
            if stop or shift>setback-.006:power=0.;stop+=1
            else:power=-float(np.clip((setback-shift)*11,.34,.56))
            cmd={'action.end_effector_position':np.zeros(3),'action.end_effector_rotation':np.zeros(3),
                 'action.gripper_close':np.ones(1),'action.control_mode':np.ones(1),'action.base_motion':np.r_[power,0.,0.,0.]}
            terminal,s=send(cmd,'body back')
            if terminal:raise Stop('native end')
            drift=(s['base']-v['base'])@M;shift=-drift[0]
            r['park']=drift
            if (np.linalg.norm(drift[1:])>.034 or np.linalg.norm(rotation(s['quat'])-M)>.062 or
                np.linalg.norm(hand(s)-ref)>.043 or not -.015<shift<.262):raise Stop('unstable departure')
            if stop>=5:break
        if stop<5 or not ((.195<shift<.245) if sign>0 and not centered else abs(setback-shift)<.017):raise Stop('base did not back off')
        anchor=s
        prior_view=initial if ('stand' in r.get('first_view',{}) or 'lateral' in r.get('first_view',{})) else None
        # A lateral wall limits parallax in the initial image. Obtain a
        # clean depth reference at the new base pose before moving the hand.
        # On a clipped single door, earlier views can miss the wrist
        # strip after the base retreats. Record the parked pose while the
        # hand is clear; the same per-pixel witness remains compulsory.
        if centered and 'capped_by_wall' in r['first_view']['lateral']:
            prior_view=grab(prefix+'parked')
        if single and glass and 'shared_vertical_m' in r:
            # The elevated arm itself can cover the return channel. Use
            # the verified withdrawal to fold before moving to the side.
            parked=grab(prefix+'parked')
            from depth import cloud
            C=cloud(parked)
            x,y,z=C.transpose(2,0,1)
            if not np.isfinite(C).all():raise Stop('unknown stow path')
            clr=(x>.096)&(x<.356)&(abs(y)<.21)&(z>1.162)&(z<1.462)
            r['stow_clutter']=int(clr.sum())
            if clr.any():raise Stop('stow obstructed')
            move('stow evidence',np.r_[.23,0.,1.30],.87,0.,True,75,.020,.096)
            prior_view=grab(prefix+'free')
        # A registration after backing away can see a region that lay
        # outside the earlier cameras. Use it for arm self-occlusion only.
        witness_only=None
        if sign>0 and not prefix and not single and 'reposition' in r.get('first_view',{}) and prior_view is None:
            parked=grab(prefix+'parked')
            from depth import cloud
            C=cloud(parked)
            x,y,z=C.transpose(2,0,1)
            if not np.isfinite(C).all():raise Stop('unknown stow path')
            clr=(x>.096)&(x<.356)&(abs(y)<.21)&(z>1.162)&(z<1.462)
            r['stow_clutter']=int(clr.sum())
            if clr.any():raise Stop('stow obstructed')
            move('stow evidence',np.r_[.23,0.,1.30],.87,0.,True,75,.020,.096)
            straight=grab(prefix+'free')
            # The elbow can still occlude the opposite depth rays. Check
            # the additional swept strip with the pre-stow observation.
            extension=(x>.096)&(x<.356)&(y>=.21)&(y<.265)&(z>1.162)&(z<1.462)
            r['extended_stow']=int(extension.sum())
            if extension.any() or .08*s['opening']>.004:raise Stop('side stow obstructed')
            move('offset stow',np.r_[.23,.055,1.30],.87,0.,True,21,.012,.096)
            if .08*s['opening']>.004:raise Stop('side stow occupied')
            witness_only=(straight,grab(prefix+'offset'))
        r[leaf]['fit']['theta']=float(a)
        move('reveal',np.r_[.237,-sign*.284,1.35],.89,0.,True,69,.022,.14)
        w=grab(prefix+'opened')
        import inside
        log=r['inner']={}
        seq=inside.sequence(w,v,h,other,sign,r['plane'],r[leaf]['fit'],log,prior_view,confirm=witness_only)
        if seq is None and prefix and log.get('alignment',1.)<.008:
            # During the second arc the closest earlier view of the sweep
            # is the free space seen before approaching the other handle.
            alt=r['opposite_check']={}
            seq=inside.sequence(w,v,h,other,sign,r['plane'],r[leaf]['fit'],alt,v)
            if seq is not None:
                r['first_check']=log
                log=r['inner']=alt
        if seq is None:raise Stop('uncertain opening')
        # The first leaf can consume the reserve when it needs an extra approach.
        # Recover time only in the contact-free segments that have a
        # continuous, measured 19 mm clearance on both palm and fingers.
        clear_fast=(sign<0 and budget-calls<240 and np.min(log['gaps'])>=.019)
        log.update(remaining=budget-calls,quick_transit=bool(clear_fast))
        yaw,targets=seq
        for name,pt in targets:
            n=94 if name in ('outside','low approach') else 24 if name=='push' else 44
            move(name,pt,np.pi/2,yaw,True,n,.007 if name!='push' else (.018 if pt is not targets[-1][1] else .010),.056,spin=sign*np.pi/2)
    try:
        if single:
            swing(v,left,right,right['sign'],r,'')
            raise Stop('single arc exhausted')
        swing(v,left,right,1.,r,'')
        import transition
        w=grab('swung')
        log=r['transfer']={}
        if not transition.verify(w,v,right,log):raise Stop('far handle lost')
        p=hand(s);p[1]-=.086
        move('unseat',p,np.pi/2,r['inner']['yaw'],True,36,.012,.073,spin=np.pi/2)
        move('stow',np.r_[.207,0.,1.31],.87,0.,True,81,.021,.096)
        s=transition.transfer(v,grab('corridor'),left,right,r['plane'],send,log)
        if s is None:raise Stop('second base')
        anchor=s
        opposite=grab('opposite')
        o=r['opposite']={}
        pair=transition.project_handles(v,opposite,(right,left),r['plane'],o)
        if not pair:raise Stop('opposite rail not confirmed')
        h,other,plane=pair
        # Either an observed lower border or a broad, low-residual
        # plane on the first door can corroborate the second radius. The
        # second door still needs agreement at both ends in both bands.
        fitted=r['left']['fit']
        if 'frame_bands' in fitted or (fitted.get('pixels',0)>=600 and fitted.get('residual',1.)<.00065):
            o['opposite_sill']=fitted['radius']
        accelerated=True
        swing(opposite,h,other,-1.,o,'right_')
        raise Stop('both arcs exhausted')
    except Stop as e:
        r['reason']=str(e)
        return r
