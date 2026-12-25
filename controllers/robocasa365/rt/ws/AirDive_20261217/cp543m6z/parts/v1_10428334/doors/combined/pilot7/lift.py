"""Side entry under the outward lip, followed by a feedback-limited geometric arc in simulation."""
from scipy.spatial.transform import Rotation as R
import numpy as np
from depth import hand,rotation
import roll
def operate(f,b,send,r,remaining):
    current=f;stages=[];r['stages']=stages
    def scene_rot(s):return R.from_quat(s['rot'])*R.from_euler('z',-np.pi/2)
    axis=b['axis']
    spin=np.pi if np.sum(scene_rot(f).as_matrix()[:,:2]*roll.pose(axis,b['pitch'],0.)[:,:2])<0 else 0.
    r['spin']=spin
    def goto(name,target,pitch,n,tol,ang_tol):
        nonlocal current
        goal=R.from_matrix(roll.pose(axis,pitch,spin))
        rec=dict(stage=name,target=target,pitch=pitch);stages.append(rec)
        for j in range(n+1):
            p=hand(current);e=target-p;v=(goal*scene_rot(current).inv()).as_rotvec()
            dist=float(np.linalg.norm(e));angle=float(np.linalg.norm(v))
            rec.update(n=j,p=p,dist=dist,angle=angle)
            if dist<tol and angle<np.deg2rad(ang_tol):return 'ok'
            if j==n:return 'unreached '+name
            # Limit lateral load as soon as both closed fingers begin to separate.
            # The hard end remains 5 mm. A nominal 1 mm opening is free.
            opening=float(current['opening']*.08)
            scale=float(np.clip(1-(opening-.0011)*210,.26,1.)) if name=='lift' else 1.
            if scale<1.:rec['min_scale']=min(rec.get('min_scale',1.),scale)
            cmd={'action.end_effector_position':scale*e/max(.042,dist),'action.end_effector_rotation':v/max(.43,angle/.38),
                 'action.gripper_close':np.ones(1),'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)}
            done,current=send(cmd,name)
            if done:return 'native end'
            q=hand(current)
            if np.linalg.norm(current['base'][:2]-f['base'][:2])>.027 or np.linalg.norm(rotation(current['quat'])-rotation(f['quat']))>.055:return 'pose drift'
            if not (np.isfinite(q).all()and q[2]>r['surface']+.165 and q[2]<1.472 and abs(q[1])<.401 and q[0]<.58):return 'outside support'
            if current['opening']*.08>.005:return 'gripper unexpectedly open'
    p=b['pitch'];t=b['point'];k=b['corner'];s=b['approach']
    for name,point,a,n,tol,ang in [
       ('centre',np.array([.248,k[1],1.242]),.65,65,.028,14.),
       ('align',k,p,52,.015,6.),('approach',s,p,50,.008,4.),
       ('glide',s*.38+t*.62,p,31,.006,4.),('seat',t,p,30,.005,4.)]:
        status=goto(name,point,a,n,tol,ang)
        if status!='ok':return status
    d=r['direction']
    length=np.clip(r.get('extended_span',r['span'])*.725-(b['bite']-.016),.167,.23)
    short='extended_span' in r and length<.2
    r['length']=length
    follow=False
    left=remaining()
    r['at_lift']=left
    reserve=left<280
    r['short_segments']=[]
    arc=np.r_[np.linspace(0.,1.19,18),np.linspace(1.26,1.82,9),np.linspace(1.89,2.24,6)]
    follow_ticks=0
    for j,angle in enumerate(arc):
        # Lift at the free tip. The visible end sweeps toward the pillar.
        y=t[1]-d*(length*(1-np.cos(angle))-.027*np.sin(angle))
        z=t[2]+.021+length*np.sin(angle)+.027*(1.-np.cos(angle))
        # An early vertical lead at the crest signals that the fingers are
        # already supported higher than the nominal descending trajectory.
        # Use the measured support, retaining all pre-existing stop guards.
        last=hand(current)
        if 1.81<=angle<=1.961 and last[2]-z>.023 and abs(last[0]-t[0])<.018 and current['opening']*.08<.003:
            if not follow:r['first_crest_adjustment']=float(angle)
            follow=True
        if follow:z=max(z,last[2]-.014)
        goal=np.r_[t[0]+.006,y,z]
        if abs(y)>.293 or not .14<goal[0]<.56 or z>1.43:return 'end of workspace'
        prior=hand(current)
        # Shorter heads have a smaller displacement per arc sample.
        # Keep the same stop conditions and permit advancement after 9
        # ticks when the new point is close and deflection is low.
        rapid=short and angle>=.91 and current['opening']*.08<.002 and np.linalg.norm(prior-goal)<.040
        # Keep a few ticks for the crest if earlier recovery used the budget.
        # No speed increase or change to force, stall or reach stops.
        n=9 if rapid else 10
        # Recover time spent waiting for deflection to relax. Only shorten
        # unloaded segments, and stop shortening once the budget covers
        # the remaining segments at their original cap.
        late=follow_ticks>0 and remaining()<10*(len(arc)-j)
        compress=(reserve and .48<=angle<1.20) or (late and .48<=angle<1.82)
        if compress and current['opening']*.08<.00165 and np.linalg.norm(prior-goal)<.035:
            n=8
            r['short_segments'].append(float(angle))
        reason=goto('lift',goal,p+.12*angle,n,.006,5.)
        if reason not in ('ok','unreached lift'):return reason
        residual=hand(current)-goal
        if abs(residual[0])>.019 or np.linalg.norm(residual)>.032:return 'blocked lift'
        # Wait for deflection to relax before advancing the next arc sample.
        if reason=='unreached lift' and angle<1.50 and np.linalg.norm(residual)>.022 and current['opening']*.08>.002:
            if np.linalg.norm(hand(current)-prior)<.003:return 'stalled under load'
            started=remaining()
            reason=goto('lift',goal,p+.12*angle,10,.017,5.)
            follow_ticks+=started-remaining()
            r['extra_ticks']=follow_ticks
            if reason not in ('ok','unreached lift'):return reason
            residual=hand(current)-goal
            if abs(residual[0])>.019 or np.linalg.norm(residual)>.032:return 'blocked follow'
        if reason!='ok'and np.linalg.norm(hand(current)-prior)<.001:return 'stalled lift'
    return 'arc exhausted'
