"""Align a lifted bottle with the line from its acting wrist to the object."""
import numpy as np
from bottle540 import crop,need


def rotate_path(obs,b,arm,path):
    home=obs.arms[arm].xyz
    ray=b.xy-home[:2]
    need(np.linalg.norm(ray)>.10,'uncertain alignment direction')
    # If the neck already points toward the workspace, preserve the original trajectory.
    cross=float(b.axis[0]*ray[1]-b.axis[1]*ray[0])
    delta=float(np.arctan2(cross,b.axis@ray))
    active=bool(b.axis[1]*ray[1]<0)
    if not active:delta=0.
    need(abs(delta)<.75,'excessive wrist turn')
    result=[];times=[]
    for i,(phase,p,opening,lean)in enumerate(path):
        fraction=np.clip(lean/1.18,0.,1.)
        yaw=b.yaw+delta*float(fraction)
        result.append((phase,p,opening,lean,yaw))
    if active:
        cloud,mask=crop(obs.camera,(0,0,1000,1000));v=cloud[mask]
        visible=(np.linalg.norm(v[:,:2]-home[:2],axis=1)>.075)&~b.observed[mask]
        foreign=v[visible]
        # Check the whole transfer between commands without relaxing original geometry.
        for (ph,a,_,la,ya),(_,d,_,ld,yd) in zip(result[3:],result[4:]):
            for u in np.linspace(0.,1.,6):
                pt=a+u*(d-a);tilt=la+u*(ld-la);yaw=ya+u*(yd-ya)
                axis=np.r_[np.array([np.cos(yaw),np.sin(yaw)])*np.cos(tilt),np.sin(tilt)]
                diff=foreign-pt
                along=np.clip(diff@axis,-b.length*.5,b.length*.5)
                need(pt[2]-abs(axis[2])*b.length*.5-b.width*.5>obs.table_z+.012,'floor in turning path')
                need(np.count_nonzero(np.linalg.norm(diff-along[:,None]*axis,axis=1)<b.width*.5+.008)<3,'blocked turn')
    return result,dict(yaw_change=delta,changed=active,projected_axis=ray.tolist())
