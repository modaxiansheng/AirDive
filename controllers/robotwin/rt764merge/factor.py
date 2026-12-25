"""Geometric approach diagnostics only. No command is ever sent by this module."""
import numpy as np,math
from columns import _inspect,_arc
from columns import visible_columns
from airdive.geometry import crop
from airdive.adapters.robotwin import _PAD
from scripts.twin_eval import Reach,action
from scipy.spatial.transform import Rotation
import cv2
from scipy.spatial import cKDTree

def boundary(xyz,pixels,mask,xy):
    adjacency=cv2.dilate(pixels.astype('uint8'),np.array([[0,1,0],[1,1,1],[0,1,0]],'uint8')).astype(bool)
    test=adjacency&mask&~pixels&np.isfinite(xyz).all(axis=2)
    target=xyz[pixels]
    accepted=np.zeros_like(pixels)
    if not test.any()or not len(target):return accepted
    coords=np.argwhere(test)
    neighbours=cKDTree(target).query(xyz[test])[0]<.012
    for y,x in coords[neighbours]:
        p=xyz[y,x]
        layer=target[abs(target[:,2]-p[2])<.006]
        obj=_arc(layer)
        if not obj:continue
        center,radius,_=obj
        if np.linalg.norm(xy-center)>.004:continue
        if abs(np.linalg.norm(p[:2]-center)-radius)>.003:continue
        accepted[y,x]=True
    return accepted

def snapshot(obs,adapt=False):
    paths,cols,cloud=lateral(obs,adapt)
    selected=[]
    for p,(_,m,_) in zip(paths,cols,strict=True):
        if not p['qualified']:continue
        r,g,b=obs.camera.rgb[m].astype(int).T
        red=int((r>np.maximum(g,b)+25).sum())
        green=int((g>np.maximum(r,b)+25).sum())
        h,s,v=cv2.split(cv2.cvtColor(obs.camera.rgb,cv2.COLOR_RGB2HSV))
        colored=m&(s>100)&(v>=80)
        yellow=int((colored&(h>=22)&(h<=37)).sum())
        orange=int((colored&(h>=5)&(h<22)).sum())
        selected.append(dict(p,votes=(red,green),warm=(yellow,orange)))
    return (selected,cloud),paths

def lateral(frame,adapt):
    offsets=(0,22.5,-22.5,45,-45,67.5,-67.5)
    xyz,ok=crop(frame.camera,(0,0,1000,1000))
    z=frame.table_z
    support=xyz[ok & (abs(xyz[:,:,2]-z)<=.003),:2]
    trial=[[]for a in offsets]
    cols=list(visible_columns(xyz,frame.camera.depth,z))
    for i,(body,pixels,cut) in enumerate(cols):
        surface=_inspect(i,body,pixels,cut,xyz,support,z)
        data=surface.row
        points=xyz[pixels]
        y,x=np.where(pixels)
        box=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
        detail=dict(i=i,box=box,clipped=bool(cut),full_eligible=bool(data['original_pose_limits']and data['top']),qualified=False)
        for row in trial:row.append(detail)
        if not data['profile']or not data['foot']or not data['upright']:
            detail['rejected']='profile/support';continue
        a,b=[_arc(points[(points[:,2]>=z+lo)&(points[:,2]<z+hi)])for lo,hi in ((.045,.059),(.061,.075))]
        if not a or not b or np.linalg.norm(a[0]-b[0])>.004 or abs(a[1]-b[1])>.004:
            detail['rejected']='contact';continue
        xy=(a[0]+b[0])*.5
        arm='left'if xy[0]<0 else 'right'
        direction=-1 if arm=='left'else 1
        origin=frame.arms[arm].xyz
        tip=np.r_[xy,z+.06]
        ray=xy-origin[:2];distance=np.linalg.norm(ray)
        detail.update(profile_height_mm=float(body.height*1000),arm=arm,tip=tip.tolist(),diameter_mm=1000*(a[1]+b[1]),support=data['support_pixels'])
        if body.height<2*(a[1]+b[1]):
            detail['rejected']='not a tall bottle profile';continue
        if not (.075<=abs(xy[0])<=.37 and -.30<=xy[1]<=.27 and .14<=distance<=.55):
            detail['rejected']='region';continue

        mask=ok&~pixels&(xyz[:,:,2]>z+.013)&(xyz[:,:,2]<z+.118)
        base=detail
        if adapt:
            matched=boundary(xyz,pixels,mask,xy)
            mask &= ~matched
            base['recovered_edges']=int(matched.sum())
        elevated=xyz[mask]
        for offset,row in zip(offsets,trial):
            detail=dict(base)
            row[-1]=detail
            a=np.deg2rad(offset)
            into=np.r_[(np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@ray)/distance,0.]
            yaw=math.atan2(into[1],into[0])
            pre=tip-.108*into
            wrist=pre-_PAD*into
            palm=tip-_PAD*into
            if np.linalg.norm(pre-origin)>.60 or min(p[0]*direction for p in (pre,wrist,palm))<.075 or any(abs(p[1])>.36 or abs(p[0])>.46 for p in (pre,wrist,palm)):
                detail['rejected']='corridor';continue
            # Verify fitted horizontal wrist orientation with the actual native command mapper.
            poses={k:np.r_[p-[0,0,-_PAD],np.array([1.,0,1.,0])/np.sqrt(2)]for k,p in [('left',pre),('right',pre)]}
            q=action(Reach(arm,tip,1.,yaw,np.pi/2,yaw),poses,{'left':1.,'right':1.}).reshape(2,8)[int(arm=='right')]
            rotation=Rotation.from_quat(np.roll(q[3:7],-1)).as_matrix()
            assert np.linalg.norm(q[:3]-palm)<1e-7 and np.linalg.norm(rotation[:,0]-into)<1e-7
            assert abs(rotation[2,1])<1e-7
            if len(elevated):
                along=np.clip((tip-elevated)@into,0.,float(np.linalg.norm(tip-wrist)))
                obstacles=np.linalg.norm((tip-elevated-along[:,None]*into)[:,:2],axis=1)<.055
                if obstacles.any():
                    detail.update(rejected='visible occluder',obstacles=int(obstacles.sum()));continue
            # Verify visible table along the ingress from both sides of the gripper.
            cross=np.array([-into[1],into[0]])
            distances=[float(np.linalg.norm(support-(tip[:2]-s*into[:2]+side*cross),axis=1).min())for side in (-.045,.045)for s in np.linspace(0,.115,6)]
            if max(distances)>.018:
                detail.update(rejected='unseen base',support_gap_mm=1000*max(distances));continue
            detail.update(qualified=True,pre=pre.tolist(),wrist=palm.tolist(),yaw=yaw,limitation='pose geometry only')
    rows=[]
    for same in zip(*trial,strict=True):
        assert len({tuple(v['box'])for v in same})==1
        first=next((i for i,v in enumerate(same)if v['qualified']),None)
        row=dict(same[first or 0])
        row.update(offset=offsets[first]if first is not None else None,
                   paths=[dict(offset=a,rejected=v.get('rejected'))for a,v in zip(offsets,same)])
        rows.append(row)
    for arm in ('left','right'):
        choices=[r for r in rows if r.get('arm')==arm and r['qualified']]
        if len(choices)>1:
            for r in choices:r.update(qualified=False,rejected='ambiguous side')
    return rows,cols,xyz[ok]
