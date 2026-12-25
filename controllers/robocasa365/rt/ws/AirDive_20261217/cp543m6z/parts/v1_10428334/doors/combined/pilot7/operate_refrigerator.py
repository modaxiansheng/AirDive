"""A vision-only upright door sweep using the free edge and body-frame feedback."""
import re
import numpy as np
from depth import cloud, hand, rotation

from side import side_profile

def direct(v):
    p=cloud(v)
    x,y,z=p.reshape(-1,3).T
    span=(z>1.00)&(z<1.70)
    rear=span&(x>.88)&(x<1.54)&(abs(y)<.32)
    if rear.sum()<220:return []
    leaves=[]
    for side in [1,-1]:
        lateral=side*y
        mask=span&(x>.105)&(x<.49)&(lateral>.11)&(lateral<.56)
        if mask.sum()<180:continue
        # Reject moving wrist geometry and background patches. A door edge
        # must form a vertically continuous column in the front workspace.
        data=np.c_[x[mask],lateral[mask],z[mask]]
        edges=[]
        for t in np.arange(.11,.485,.01):
            q=data[np.abs(data[:,0]-t)<.009]
            if len(q)<160:continue
            lo,hi=np.percentile(q[:,2],[3,97])
            if hi-lo<.25:continue
            if len(np.unique(np.floor(q[:,2]*20)))<6:continue
            a,b=np.percentile(q[:,1],[6,94])
            if not .025<b-a<.19:continue
            edges.append(dict(x=float(np.median(q[:,0])),y=float((a+b)*.5),
                              side=side,extent=float(b-a),height=float(hi-lo),pixels=len(q)))
        if not edges:continue
        front=edges[0]['x']
        edge=max([e for e in edges if e['x']<front+.023],key=lambda e:e['pixels'])
        if not .12<edge['x']<.44 or edge['y']>.48:continue
        neighbours=data[(data[:,0]<edge['x']+.12)&(np.abs(data[:,1]-edge['y'])<.14)]
        edge['outer']=float(np.percentile(neighbours[:,1],99))
        leaves.append(edge)
    return leaves

def detect(v):
    leaves={d['side']:d for d in direct(v)}
    p=cloud(v)
    for side in [1,-1]:
        d=leaves.get(side)
        if d is not None and d['x']<=.345:continue
        alt=side_profile(p,side)
        if alt is not None and (d is None or d['x']>alt['x']+.075):
            leaves[side]=alt
    return list(leaves.values())

def trajectory(edge):
    # Position units in metres. Keep a closed gripper away from the cabinet
    # interior, sweep from outside and follow the arc with an inward preload.
    x,y,s=edge['x'],edge['y'],edge['side']
    reach=float(np.clip(edge['outer']+.109,y+.192,.609))
    if s>0:reach=min(reach,.567)
    behind=float(np.clip(x-.148,.075,.155))
    h=1.135
    radius=.305
    hx=x+.417
    def waypoint(label,front,lat,high=h,iters=33,tol=.018):
        return label,np.array([front,s*lat,high]),iters,tol
    yield waypoint('retract',behind,0.,1.232,39,.041)
    yield waypoint('along edge',behind,reach,1.167,56,.043)
    yield waypoint('outside handle',x+(.069 if s>0 else .135),reach,h,45,.034)
    if s<0:
        yield waypoint('engage',x+.124,y+.114,h,28,.037)
    for a in np.linspace(0.,np.pi/2,10):
        yield waypoint('arc',hx-radius*np.cos(a)-.061*np.sin(a),
                       y-radius*np.sin(a)+.061*np.cos(a),h,12,.020)
    yield waypoint('seat',min(.699,hx+.018),y-.253,h,18,.028)
    yield waypoint('release',x+.065,y-.185,1.224,45,.044)
    yield waypoint('return',min(x-.049,.207),0.,1.245,46,.042)

def point_forward(current, pitch):
    # Keep the palm and forearm on the robot side of the free edge.
    from scipy.spatial.transform import Rotation
    r=Rotation.from_quat(np.asarray(current,dtype=float))
    desired=Rotation.from_euler('y',-pitch)*Rotation.from_euler('x',np.pi)
    err=(desired*r.inv()).as_rotvec()
    return err/max(.5,np.linalg.norm(err)/.35)

def command(step,orientation,pitch):
    x=np.asarray(step,dtype=float)
    assert x.shape==(3,) and np.isfinite(x).all()
    x=x/max(np.linalg.norm(x),.050)
    return {'action.end_effector_position':x,'action.end_effector_rotation':point_forward(orientation,pitch),
        'action.gripper_close':np.ones(1),'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)}

def run(instruction,v,send,grab,budget):
    if not re.fullmatch(r'close (?:the )?(?:refrigerator|fridge)(?: doors?)?[.!]?',instruction.strip().lower()):
        return dict(reason='not a standalone closure')
    leaves=detect(v)
    report=dict(leaves=leaves,segments=[],reason='no visible upright door')
    if not leaves:return report
    pos=hand(v);count=0;rot=v['rot']
    if np.linalg.norm(pos[:2])>.56 or pos[2]<.95:return dict(reason='unsupported posture')
    # Put the easier (shorter lateral approach) leaf first to reduce
    # near-limit folding of the arm before crossing to the second side.
    leaves.sort(key=lambda e:e['outer'])
    for k,edge in enumerate(leaves):
        if k:
            # The first sweep can move the base; re-express the unmoved
            # second edge using only the measured change in base pose.
            s=edge['side']
            u=np.array([[edge['x'],s*edge[key],0.]for key in ('y','outer')])
            delta=np.asarray(state['base'])-np.asarray(v['base'])
            current=(u@rotation(v['quat']).T-delta)@rotation(state['quat'])
            moved={**edge,'x':float(current[0,0]),'y':float(current[0,1]*s),'outer':float(current[1,1]*s)}
            report.setdefault('shifted',[]).append(moved)
            if not .104<moved['x']<.40 or not .13<moved['y']<.55:
                report['reason']='lost workspace'
                return report
            edge=moved
        for label,target,n,tol in trajectory(edge):
            if not (0.<target[0]<.735 and abs(target[1])<.62 and .95<target[2]<1.35):
                report['reason']='outside workspace';return report
            seg=dict(leaf=k,stage=label,target=target,start=count)
            report['segments'].append(seg)
            prev=float(np.linalg.norm(target-pos))
            history=[prev]
            extendible=label in ('outside handle','retract')
            for j in range(n+(24 if extendible else 0)):
                if j==n:
                    # Keep only a short, still converging reach. Stop if it
                    # has flattened, if deflection grows, or if too far.
                    gain=history[-9]-prev
                    if not (.087<prev<.13 and gain>.0015):break
                    seg.update(extension=True,recent_gain=gain)
                elif j>n and j%6==n%6 and history[-7]-prev<.0007:
                    break
                if count>=budget:report['reason']='budget';return report
                if prev<tol:break
                pitch=.87 if label in ('along edge','retract') else 1.08
                if edge['side']<0 and edge['y']<.285:
                    pitch=.60 if label in ('along edge','retract')else .89
                done,state=send(command(target-pos,rot,pitch),label)
                rot=state['rot']
                count+=1
                pos=hand(state)
                prev=float(np.linalg.norm(target-pos))
                history.append(prev)
                seg.update(last=pos,err=prev,steps=j+1)
                if done:report['reason']='native end';return report
                if np.linalg.norm(state['base'][:2]-v['base'][:2])>.07 or not np.isfinite(pos).all():
                    report['reason']='unverified posture';return report
            if prev>max(.120 if label in ('seat','arc')else .087,tol):
                report['reason']='tracking stalled';return report
        report['reason']='sweep complete'
    return report
