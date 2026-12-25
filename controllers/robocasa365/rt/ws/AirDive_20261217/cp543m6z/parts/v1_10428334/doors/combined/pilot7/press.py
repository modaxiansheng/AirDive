"""Measured tilt-press-retreat in the robot frame, using only permitted feedback."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from depth import hand,rotation
import roll
def issue(goal,pose,s):
    q=R.from_quat(np.asarray(s['rot'],dtype=float))
    q=q*R.from_euler('z',-np.pi/2)
    err=(R.from_matrix(pose)*q.inv()).as_rotvec()
    step=goal-hand(s)
    cmd={'action.end_effector_position':step/max(.046,np.linalg.norm(step)),
        'action.end_effector_rotation':err/max(.44,np.linalg.norm(err)/.45),
        'action.gripper_close':np.ones(1),'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)}
    return cmd,float(np.linalg.norm(err)),float(np.linalg.norm(step))
def press(f,p,n,angle,send,r,grab,confirmed):
    s=f;moves=r['moves']=[]
    pitch=float(np.arccos(-n[2]))
    reference=R.from_quat(s['rot'])*R.from_euler('z',-np.pi/2)
    if np.sum(reference.as_matrix()[:,:2]*roll.pose(n,.6*pitch,angle)[:,:2])<0:
        angle+=np.pi
    r['roll_branch']=angle
    def go(label,offset,tilt,limit,tol,degrees,dwell=0):
        nonlocal s
        goal=p+offset*n
        pose=roll.pose(n,pitch*tilt,angle)
        u=dict(stage=label,offset=offset);moves.append(u)
        settle=(r.get('type_check')or{}).get('broad_support',0)>=4 and label in ('align','push')
        prior=None
        for j in range(limit+1):
            cmd,err,dist=issue(goal,pose,s)
            deg=np.rad2deg(err)
            u.update(steps=j,hand=hand(s),angle=deg,error=dist,width=s['opening']*.080)
            stable=True
            if settle:
                motion=hand(s)-prior if prior is not None else np.zeros(3)
                prior=hand(s).copy()
                delta=goal-prior-1.9*motion
                cap=.37 if label=='align' else .266
                cmd['action.end_effector_position']=delta/max(.046,np.linalg.norm(delta)/cap)
                stable=np.linalg.norm(motion)<.0017 and dist<.005
            if j>=dwell and dist<tol and deg<degrees and stable:return 'reached'
            if j==limit:return 'not reached'
            done,s=send(cmd,label)
            if done:return 'native end'
            if not np.isfinite(hand(s)).all() or np.linalg.norm(s['base'][:2]-f['base'][:2])>.038:
                return 'posture drift'
        return 'not reached'
    for name,offset,tilt,lim,tol,deg in [('approach',-.155,.6,68,.013,10.),('align',-.072,1.,48,.008,3.)]:
        why=go(name,offset,tilt,lim,tol,deg)
        if why!='reached':return name+' '+why
        if s['opening']*.080>.002:return 'finger position'
        if name=='approach':
            w=grab('wrist')
            if not confirmed:
                if r.get('inspect_only'):
                    import neutral
                    goal=neutral.verify_frame(f,w,p,n,angle,r,state=s)
                    if goal is None:return 'wrist verification required'
                else:
                    import legend
                    goal=legend.resolve(f,w,p,n,angle,r,state=s)
                if goal is None:return 'neutral key identity unresolved'
                r['confirmed_target']=goal
                if np.linalg.norm(p-goal)>.001:
                    angle=r.get('corrected_roll',angle)
                    p=goal
                    why=go('cross to start',-.155,.6,28,.010,7.)
                    if why!='reached':return 'key shift '+why
                    if s['opening']*.080>.002:return 'finger position'
    last=hand(s)
    advance=r['progress']=[]
    for offset in [-.047,-.027,-.015,-.005,.004,.011]:
        why=go('push',offset,1.,12,.003,3.,4)
        if why not in ('reached','not reached'):return why
        now=hand(s)
        advance.append(float((now-last)@n))
        last=now
        err=now-p
        if np.linalg.norm(err-(err@n)*n)>.014 or moves[-1]['angle']>4. or advance[-1]<.002 or s['opening']*.080>.004:
            break
    if r.get('reverse_tilt'):
        # Walk the approach corridor in reverse with four short waypoints.
        for alpha in [1.,.75,.50,.25,0.]:
            why=go('tilt release',-.155+.083*alpha,.6+.4*alpha,29,.005,3.)
            if why!='reached':return 'tilt release '+why
        why=go('withdraw',-.175,.6,23,.010,7.)
        if why!='reached':return 'withdraw '+why
        return 'no native completion after retreat'
    # Withdraw along the same plane normal. No signal from the hidden button.
    for offset in (-.115,-.175):
        why=go('withdraw',offset,1.,23,.010,7.)
        if why!='reached':return 'withdraw '+why
    return 'no native completion after retreat'
