"""Transfer the camera and arm from an open door to its opposite handle."""
from depth import hand,rotation
from inside import project
import numpy as np

def verify(v,ref,h,log):
    scene,_,_=project(v,ref)
    x,y,z=scene.T
    a=scene[(abs(x-h['x'])<.014)&(abs(y-h['y'])<.014)&(abs(z-h['z'])<.066)]
    n=len(a);log['bar_count']=n
    if n<28 or np.ptp(a[:,2])<.055:return False
    m=np.median(a,axis=0);log['rail_xy']=m[:2]
    return bool(np.linalg.norm(m[:2]-[h['x'],h['y']])<.010)

def transfer(frame,s,left,right,plane,send,log):
    scene,b,U=project(s,frame)
    # Leave the worktop margin, and end with room for a mirrored arm arc.
    dest=np.r_[-.042,right['y']-.116,0.]
    # A tall unit can hide outside the transfer corridor but still block the
    # next arc. Move less sideways, leaving the unchanged close-range veto.
    rx,ry,rz=(scene-dest).T
    edge=(rx>-.39)&(rx<.15)&(ry<-.265)&(ry>-.415)&(rz>.65)&(rz<1.0)
    if int(edge.sum())>16:
        delta=float(.429+ry[edge].max())
        if not .012<delta<.103:return None
        dest[1]+=delta
        log.update(edge_points=int(edge.sum()),shorten=delta)
    p=hand(s)
    log.update(dest=dest,base=b)
    if not (-.38<dest[1]<-.17 and -.24<b[0]<-.17 and abs(b[1])<.036):return None
    if not (.172<p[0]<.27 and abs(p[1])<.056 and 1.25<p[2]<1.38):return None
    x,y,z=scene.T
    base=(x>-.414)&(x<.141)&(y<.13)&(y>dest[1]-.26)&(z>.65)&(z<1.06)
    base&=(x>b[0]+.103)|(y<b[1]-.146)
    wrist=(x>.074)&(x<.281)&(y>dest[1]-.082)&(y<.052)&(z>1.192)&(z<1.386)
    log.update(obstacles=int(base.sum()),wrist=int(wrist.sum()))
    if base.any()or wrist.any():return None
    ref=rotation(frame['quat']);settle=0
    for j in range(61):
        drift=(s['base']-frame['base'])@ref
        error=dest-drift
        if np.linalg.norm(error)<.005 or settle:velocity=np.zeros(2);settle+=1
        else:
            dv=error@ref.T@rotation(s['quat'])
            velocity=dv[:2]/max(.046,np.linalg.norm(dv)/.631)
        cmd={'action.end_effector_position':np.zeros(3),'action.end_effector_rotation':np.zeros(3),
             'action.gripper_close':np.ones(1),'action.control_mode':np.ones(1),'action.base_motion':np.r_[velocity,0.,0.]}
        terminal,s=send(cmd,'opposite base')
        now=(s['base']-frame['base'])@ref
        log.update(n=j+1,moved=now)
        if terminal or (not -.254<now[0]<-.014 or not dest[1]-.032<now[1]<.061 or abs(now[2])>.017 or
            np.linalg.norm(rotation(s['quat'])-ref)>.071 or np.linalg.norm(hand(s)-p)>.041):return None
        if settle>=4:break
    if settle<4 or np.linalg.norm(now-dest)>.014:return None
    return s

def project_handles(frame,f,handles,plane,log):
    _,b,U=project(f,frame)
    if np.linalg.norm(U-np.eye(3))>.038:return
    if not verify(f,frame,handles[0],log):return
    def convert(h):
        loc=(np.r_[h['target_x'],h['y'],h['z']]-b)@U.T
        pos=(np.r_[h['x'],h['y'],h['z']]-b)@U.T
        return dict(h,x=pos[0],target_x=loc[0],y=loc[1])
    h,o=map(convert,handles)
    pt=(np.r_[plane,handles[0]['y'],1.48]-b)@U.T
    log.update(rail=h,other=o,plane=float(pt[0]))
    return h,o,float(pt[0])
