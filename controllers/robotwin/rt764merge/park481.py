"""Optional independent intervention at the existing handoff clearance waypoint.
Only interacts with the open gripper, after release. Does not change placement.
"""
from unittest.mock import patch
import numpy as np

# Public ALOHA AgileX maximum finger travel in metres, gripper_scale[1].
_HALF_OPEN=.045

def gap(point,start,end):
    d=end-start
    t=float(np.clip((point-start)@d/max(1.e-12,d@d),0.,1.))
    return float(np.linalg.norm(point-(start+t*d)))

def rank_policy(row,events):
    prior=row._rank
    def rank(obs,servo,detail,future):
        move=servo.move;count=0
        def guided(arm,xyz,opening,yaw,phase,**kw):
            nonlocal count
            if phase=='approach':count+=1
            if phase!='clear' or detail['at_step']!=0:
                return move(arm,xyz,opening,yaw,phase,**kw)
            if opening!=1. or count not in (1,2):
                raise row.PlanningError('inconsistent row clearance')
            i=detail.get('execution_order',(0,2,1))[count]
            source=np.asarray(detail['parts'][i])
            goal=np.asarray(detail['goals'][i])
            home=np.asarray(servo.env.origin[arm])[:2]
            current=gap(xyz[:2],source,goal)
            away=gap(home,source,goal)
            limit=2*_HALF_OPEN
            ev=dict(arm=arm,next_slot=i,old=xyz.tolist(),park_gap=current,home_gap=away,min_gap=limit,changed=False)
            events.append(ev)
            if current>=limit:
                return move(arm,xyz,opening,yaw,phase,**kw)
            if not away>=limit:
                ev['stop']='no parked clearance'
                raise row.PlanningError(ev['stop'])
            target=xyz.copy();target[:2]=home
            ev.update(changed=True,new=target.tolist())
            result=move(arm,target,opening,yaw,phase,**kw)
            if not servo.done:
                observed=servo.env.proprio()[arm]
                ev['actual_gap']=gap(observed.xyz[:2],source,goal)
                if not ev['actual_gap']>=limit:
                    ev['stop']='insufficient measured handoff clearance'
                    raise row.PlanningError(ev['stop'])
            return result
        with patch.object(servo,'move',guided):
            return prior(obs,servo,detail,future)
    return rank
