"""Turn on the tap and then trace opposite arcs near the visible outlet."""
import numpy as np
import faucet,spout,lever,rinse_servo as servo,stereo
from depth import hand,rotation,cloud
def run(instruction,v,send,grab,budget):
    text=' '.join(instruction.casefold().strip(' .').replace('manuever','maneuver').split())
    if text!='turn on the sink and maneuver the spout to wash all locations of the sink basin':
        return dict(reason='unknown instruction')
    r={};count=0;last=v
    def step(c,phase):
        nonlocal count,last
        count+=1
        done,last=send(c,phase)
        if phase=='hold' and np.linalg.norm(rotation(last['quat'])-rotation(v['quat']))>.045:
            r['turn_drift']=True
        return done,last
    right=grab('right')
    f,r['reason']=faucet.uncover(v,step,grab,r)
    if f is None:return r
    q,r['reason']=lever.locate(f,r)
    if q is None:
        r['first_rejection']=r['reason']
        q,r['reason']=stereo.rescue(v,right,f,r)
    if q is None:return r
    target=spout.estimate(f,r)
    if target is None:return dict(r,reason='missing spout')
    before=r['reason']=servo.drive(f,q,step,r)
    r['opening_end']=dict(step=count,reason=before)
    if before!='no native completion' or count+120>=budget:return r
    # Re-express the measured shaft in the now stationary chassis frame. This
    # also prevents lever-induced heading changes from shifting both arcs.
    ref=rotation(f['quat']);now=rotation(last['quat'])
    U=ref.T@now;delta=(last['base']-f['base'])@now
    stem=target[:3]@U-np.r_[delta[:2],0.]
    if np.linalg.norm(delta)>.038 or np.linalg.norm(U-np.eye(3))>.125:
        return dict(r,reason='unreliable shaft transformation')
    w=grab('released')
    tmp=dict(surface=r['surface'],pairs=[dict(stem=stem[:2])])
    if 'tower_rows' in r:tmp['reference']=r['tip']@U-np.r_[delta[:2],0.]
    q2=spout.estimate(w,tmp)
    r['confirm']=tmp
    if q2 is None:
        # The wrist can occlude the second view. Move it back on the dry
        # side, check that the chassis stays still, and observe once more.
        start=hand(w)
        local=cloud(w).reshape(-1,3)
        target_clear=np.r_[stem[0]-target[3]-.13,min(stem[1]-.172,-.16),start[2]]
        r['park_target']=target_clear
        target_clear[0]=np.clip(target_clear[0],.27,.45);target_clear[1]=np.clip(target_clear[1],-.34,-.12)
        if not (1.0<start[2]<1.25 and start[1]<stem[1]-.03 and start[0]<stem[0]-.02):
            return dict(r,reason='unverified lever release')
        # Reject counter clutter along the proposed withdrawal.
        band=(local[:,0]>target_clear[0]-.032)&(local[:,0]<start[0]-.043)&(abs(local[:,2]-start[2])<.035)
        block=band&(local[:,1]>target_clear[1]-.022)&(local[:,1]<start[1]+.019)
        # The arm itself lies in this corridor. Only points that are not on the robot count.
        import arm,see
        q=arm.solve(arm.START,see.tob(w,w['hand'])-[0,0,w['base'][2]],see.handrot(w),n=200,pull=.02)[0]
        block&=~see.robot(see.cloud(w),w,q).ravel()
        r['park_points']=int(block.sum())
        if block.sum()>3:return dict(r,reason='obstruction in retreat')
        for j in range(44):
            err=target_clear-hand(last)
            if np.linalg.norm(err)<.019:break
            c={'action.end_effector_position':err/max(.052,np.linalg.norm(err)/.58),
               'action.end_effector_rotation':np.zeros(3),'action.gripper_close':np.ones(1),
               'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)}
            done,_=step(c,'clear camera')
            if done:return dict(r,reason='native end')
            if (np.linalg.norm(last['base']-w['base'])>.015 or np.linalg.norm(now-rotation(last['quat']))>.030
                    or abs(hand(last)[2]-start[2])>.024):
                return dict(r,reason='retreat drift')
        else:
            r['retreat_short']=float(np.linalg.norm(err))
            if np.linalg.norm(err)>.09:return dict(r,reason='retreat blocked')
        w=grab('uncovered')
        U=ref.T@rotation(last['quat']);delta=(last['base']-f['base'])@rotation(last['quat'])
        stem=target[:3]@U-np.r_[delta[:2],0.]
        tmp=dict(surface=r['surface'],pairs=[dict(stem=stem[:2])])
        if 'tower_rows' in r:tmp['reference']=r['tip']@U-np.r_[delta[:2],0.]
        q2=spout.estimate(w,tmp)
        r['second_confirmation']=tmp
    if q2 is None:
        # The outlet was measured before the hand came near and only the lever was touched. If the arm still hides it,
        # carry that measurement into the present chassis frame instead of giving up.
        q2=np.r_[stem[0],stem[1],target[2]+delta[2],target[3]];r['outlet_from_first_view']=True
    if np.linalg.norm(q2[2:]-target[2:])>.043:
        return dict(r,reason='outlet not reconfirmed')
    r['reason']=spout.guide(w,q2,last,step,grab,r,budget-count)
    return r
