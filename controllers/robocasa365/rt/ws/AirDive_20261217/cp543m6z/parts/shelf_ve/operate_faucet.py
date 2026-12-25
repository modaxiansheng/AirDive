"""Observe a visually supported sink, move the wrist out of view, then reacquire."""
import numpy as np
from depth import hand,cloud
def supported(v,r):
    xyz=cloud(v).reshape(-1,3)
    x,y,z=xyz.T
    region=(x>.34)&(x<1.3)&(z>.81)&(z<1.05)&(np.abs(y)<.7)
    a,b=np.histogram(z[region],bins=np.arange(.807,1.05,.005))
    if max(a)<320:return False
    surface=np.median(z[region&(np.abs(z-b[np.argmax(a)]-.0025)<.005)])
    basin=(x>.31)&(x<.76)&(abs(y)<.4)&(z<surface-.045)&(z>surface-.29)
    upright=(x>.45)&(x<.85)&(abs(y)<.215)&(z>surface+.075)&(z<surface+.34)
    # The shoulder sees part of its own elbow. Test only the lateral
    # free space between the initial fist and the right side.
    swept=(x>.075)&(x<.335)&(y<-.13)&(y>-.436)&(z>1.05)&(z<1.35)
    r.update(surface=surface,basin=int(basin.sum()),upright=int(upright.sum()),blocked=int(swept.sum()))
    return r['basin']>=145 and r['upright']>=40 and r['blocked']<25
def uncover(v,send,grab,r):
    if not supported(v,r):return None,'unconfirmed basin or side space'
    s=v; p=hand(v)
    if not .14<p[0]<.36 or abs(p[1])>.14 or not 1.19<p[2]<1.4:return None,'posture'
    goal=np.array([.215,-.302,1.201])
    for i in range(38):
        delta=goal-p
        if np.linalg.norm(delta)<.025:break
        cmd={'action.end_effector_position':delta/max(.055,np.linalg.norm(delta)),
            'action.end_effector_rotation':np.zeros(3),'action.gripper_close':np.ones(1),
            'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)}
        terminal,s=send(cmd,'expose sink')
        if terminal:return None,'native end'
        p=hand(s);r['clearance']=p
        if not np.isfinite(p).all() or np.linalg.norm(s['base'][:2]-v['base'][:2])>.035:return None,'posture drift'
    if not (.125<p[0]<.275 and -.373<p[1]<-.246 and 1.115<p[2]<1.287):return None,'hand still obstructs'
    return grab('panel'),'hand clear'
def run(instruction,v,send,grab,budget):
    if ' '.join(instruction.casefold().strip(' .').split())!='turn on the sink faucet':
        return dict(reason='instruction')
    r={}
    right=grab('right')
    f,r['reason']=uncover(v,send,grab,r)
    if f is not None:
        import lever,servo
        q,r['reason']=lever.locate(f,r)
        if q is None:
            import stereo
            r['first_rejection']=r['reason']
            q,r['reason']=stereo.rescue(v,right,f,r)
        if q is not None:r['reason']=servo.drive(f,q,send,r)
    return r
