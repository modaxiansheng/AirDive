"""Withdraw the open hand from a supported object without observing simulator state."""
import numpy as np
from scipy.spatial.transform import Rotation
from tray import mesh,gap,require,mm
from airdive.geometry import crop

def retraction(obs,log,coords,here,info):
    forward=(coords[4]-coords[3])/.095
    require(abs(np.linalg.norm(forward)-1.)<.001 and abs(forward[2])<1.e-6,'Unverified tray axis')
    current=float((coords[5]-here)@forward)
    require(.080<current<.14,'Tool has not cleared the shelf')
    center=here.copy()
    center[2]=max(obs.table_z+.225,here[2]+.040)
    require(center[2]-obs.table_z<.275,'Outside inspected departure volume')
    distance=float(np.clip(.28-current,.090,.210))
    P,v=crop(obs.camera,(0,0,1000,1000));cloud=P[v]
    rel=np.linalg.norm(cloud[:,:2]-np.array(log['rim_center']),axis=1)
    cup=cloud[(rel<log['radius_mm']*.001+.026)&(cloud[:,2]>obs.table_z+.003)&(cloud[:,2]<obs.table_z+log['cup_height_mm']*.001+.004)]
    require(len(cup)>18,'No measured payload after release')
    # Retain the full initial cloud and add an envelope for the released, upright object.
    moved=cup+coords[5]-coords[1]-[0.,0.,.005]
    pc=np.vstack((cloud,moved))
    c,s=np.cos(log['yaw']),np.sin(log['yaw'])
    rot=Rotation.from_rotvec(-log['pitch']*np.asarray(log['axis'])).as_matrix()@np.array([[-s,c,0.],[c,s,0.],[0.,0.,-1.]])
    H,L,R=mesh()
    body=[np.vstack((H,H*[-1,-1,1]))@rot.T]
    for finger,sgn in [(L,-1),(R,1)]:
        body.append(np.vstack([finger+[sgn*w,0.,0.]for w in (.035,.040)])@rot.T)
    def margin(a,b):
        return min(gap(pc,np.vstack([g+a,g+b]))for g in body)
    reserve=distance+.025
    gaps=[margin(here,center),margin(center,center-reserve*forward)]
    info.update(current_mm=mm(current),start=here.tolist(),raised=center.tolist(),shift_mm=mm(distance),margin_mm=mm(gaps),reserve_mm=25.)
    require(min(gaps)>.007,'No open-gripper departure')
    return center,-forward,distance,margin

def move(servo,obs,log,coords):
    from translate import translate
    state=servo.env.proprio()['right']
    require(state.opening>.90,'Release insufficient before stowing')
    info=log['withdrawal']={}
    center,axis,distance,margin=retraction(obs,log,coords,state.xyz,info)
    servo.move('right',center,1.,log['yaw'],'raise after release',tolerance=.0025)
    if servo.done:return
    raised=servo.env.proprio()['right']
    require(np.linalg.norm(raised.xyz-center)<.005 and raised.opening>.90,'Withdrawal pose unverified')
    g=margin(raised.xyz,raised.xyz+(distance+.025)*axis)
    info['measured_margin_mm']=mm(g)
    require(g>.007,'Measured withdrawal blocked')
    translate(servo,axis,distance,0,-1.,info)
