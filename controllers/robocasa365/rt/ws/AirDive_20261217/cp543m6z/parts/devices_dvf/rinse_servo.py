"""Approach the open side of a short lever and push it outward using only the hand pose."""
from scipy.spatial.transform import Rotation as R
import numpy as np
from depth import hand, cloud
import roll
def drive(f,slot,send,r):
    x,y,top=slot
    item=r['pairs'][0];lx,ly,tip=item['lever']
    if not (.62<x<.804 and 1.01<tip<1.18):return 'unsupported reach'
    stage=[];r['stages']=stage
    point=np.array([x+.007,y,top-.017])
    side_open=ly-.062
    # Closed, narrow dimension across the lever. Check the gap and keep a
    # raised tool far enough from the vertical pipe at the entry.
    pc=cloud(f).reshape(-1,3)
    spare=pc-point
    obstacle=(spare[:,0]>-.23)&(spare[:,0]<-.046)&(abs(spare[:,1])<.022)&(abs(spare[:,2])<.052)
    r['obstacles']=int(obstacle.sum())
    if r['obstacles']>=6:return 'obstruction in front'
    pose=R.from_quat(f['rot'])*R.from_euler('z',-np.pi/2)
    # Enter from the right so the wide forearm passes outside the
    # protruding neck; finish with a narrow finger pair from above.
    yaw=.645
    axis=np.array([np.cos(yaw),np.sin(yaw),0.])
    r['yaw']=yaw
    free=pc-point
    prism=(free[:,0]>-.23)&(free[:,0]<.016)&(free[:,1]<-.04)&(free[:,1]>-.21)&(free[:,2]>.045)&(free[:,2]<.16)
    r['above_count']=int(prism.sum())
    if r['above_count']>16:return 'occluded upper corridor' 
    roll_angle=np.pi/2
    if np.sum(pose.as_matrix()[:,:2]*roll.pose(axis,.83,roll_angle)[:,:2])<0:roll_angle+=np.pi
    r['roll']=float(roll_angle)
    s=f
    def move(phase,target,pitch,n,tol,rot_tol):
        nonlocal s
        goal=R.from_matrix(roll.pose(axis,pitch,roll_angle))
        rec=dict(phase=phase,goal=target,steps=0);stage.append(rec)
        for j in range(n+1):
            p=hand(s);err=target-p
            quat=R.from_quat(s['rot'])*R.from_euler('z',-np.pi/2)
            rv=(goal*quat.inv()).as_rotvec()
            dist,ang=map(float,(np.linalg.norm(err),np.linalg.norm(rv)))
            rec.update(hand=p,dist=dist,angle=ang,steps=j)
            if dist<tol and ang<rot_tol:return 'ok'
            if j==n:return 'unreached '+phase
            cmd={'action.end_effector_position':err/max(.048,dist),
                'action.end_effector_rotation':rv/max(.45,ang/.36),
                'action.gripper_close':np.ones(1),'action.control_mode':np.zeros(1),
                'action.base_motion':np.zeros(4)}
            done,s=send(cmd,phase)
            if done:return 'native end'
            if np.linalg.norm(s['base'][:2]-f['base'][:2])>.038 or not np.isfinite(hand(s)).all():return 'unverified base'
        return 'missing'
    for phase,p,pitch,n,tol,degrees in (
       ('face',np.array([.364,y-.176,max(1.145,top+.067)]),.92,62,.036,13.),
       ('square',np.array([x-.148,y-.118,top+.062]),1.17,55,.022,9.),
       ('over lever',np.array([x-.038,y-.035,top+.051]),1.28,42,.018,8.),
       ('slot',np.array([x-.009,y+.005,top+.043]),1.31,34,.011,6.),
       ('enter',point,1.31,36,.010,5.)):
        reason=move(phase,p,pitch,n,tol,np.deg2rad(degrees))
        if reason!='ok':return reason
        if s['opening']*.08>.005:return 'fingers not closed'
    # The run is over as soon as the native interface stops. Retire if
    # the hand deviates from the measured contact plane during the push.
    for target_y in np.linspace(y,side_open,8)[1:]:
        target=point.copy();target[1]=target_y
        reason=move('open',target,1.31,13,.004,np.deg2rad(5.))
        if reason not in ('ok','unreached open'):return reason
        err=hand(s)-target
        if np.linalg.norm(err[[0,2]])>.017 or abs(err[1])>.038:break
    else:
        # A compliant lever can lag a straight push by about a finger width.
        # Hold the last command only while the hand actually advances.
        drift=hand(s)-target
        while .006<drift[1]<.038 and np.linalg.norm(drift[[0,2]])<.017 and r.get('holds',0)<3:
            r['holds']=r.get('holds',0)+1
            reason=move('hold',target,1.31,12,.004,np.deg2rad(5.))
            if reason not in ('ok','unreached hold'):return reason
            last=drift
            drift=hand(s)-target
            if last[1]-drift[1]<.0015:break
        # Extend along the estimated arc if elastic lag remains and the lever
        # was tall enough to allow free downward travel. Check the 3-D corridor
        # on the actual image before the first extension.
        if r.get("holds")==3 and not r.get("turn_drift") and .009<drift[1]<.025 and tip-r['surface']>.11:
            b=pc-target
            occlusion=(abs(b[:,0])<.043)&(b[:,1]<.009)&(b[:,1]>-.060)&(abs(b[:,2])<.043)
            r['outside_occupancy']=int(occlusion.sum())
            if r['outside_occupancy']<3:
                root=target.copy()
                for radius in (.010,.020,.030):
                    last_hand=hand(s)
                    target=root-[0.,radius,.32*radius]
                    err=last_hand-target
                    if np.linalg.norm(err[[0,2]])>.016 or err[1]>.038:break
                    reason=move('arc',target,1.31,13,.004,np.deg2rad(5.))
                    if reason not in ('ok','unreached arc'):return reason
                    err=hand(s)-target
                    if np.linalg.norm(err[[0,2]])>.017 or abs(err[1])>.038 or hand(s)[1]>last_hand[1]-.0015:break
                else:
                    # Extra sweep only when the actual wrist keeps tracking a
                    # compliant lever and the external continuation is unobstructed.
                    d=pc-target
                    m=(abs(d[:,0])<.049)&(d[:,1]<.009)&(d[:,1]>-.065)&(abs(d[:,2])<.071)
                    r['far_occupancy']=int(m.sum())
                    if not m.any() and abs(err[1])<.030 and target[2]-r['surface']>.095:
                        for radius in (.037,.044,.051,.058,.065):
                            start=hand(s)
                            desired=root-[0.,radius,.0096+.48*(radius-.030)]
                            if desired[2]-r['surface']<.080 or np.linalg.norm(desired-start)>.038:break
                            reason=move('roll',desired,1.31,16,.004,np.deg2rad(5.))
                            if reason not in ('ok','unreached roll'):return reason
                            e=hand(s)-desired
                            if np.linalg.norm(e[[0,2]])>.017 or abs(e[1])>.038 or hand(s)[1]>start[1]-.0015:break
    reason=move('release',hand(s)-[.104,0.,0.],1.36,25,.02,.18)
    return 'no native completion'if reason=='ok'else reason
