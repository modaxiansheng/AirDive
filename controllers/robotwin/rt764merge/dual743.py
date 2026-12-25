"""Observable bilateral clearance. All scene coordinates are public depth projections."""
import os,math,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import cv2,arm,paired
from airdive.geometry import crop
from airdive.planner import PlanningError

def stl(data):
    n=int.from_bytes(data[80:84],'little')
    if 84+n*50!=len(data):raise PlanningError('STL size')
    d=np.dtype([('n','<3f'),('v','<9f'),('id','<u2')])
    raw=np.frombuffer(data,offset=84,count=n,dtype=d)['v']
    return raw.reshape(-1,3).astype(float)

def pads():
    root=Path(os.environ['RTROOT'])/'assets/embodiments/aloha-agilex'
    arm.load_bytes(root/'config.yml',arm.CONFIG)
    robot=ET.fromstring(arm.load_bytes(root/'urdf/arx5_description_isaac.urdf',arm.URDF))
    digest=['ec3d40b39cccde0075ca3d16603f14f180fce41a46b446473d384def7a1b0be0',
            '29f7a8379cad81797e82e4ba099455cc275ac6ac5bb9e264ce46719fd7d2bb60']
    boxes=[]
    for tag in ('fl','fr'):
        sides=[]
        for i in (7,8):
            key=tag+'_joint'+str(i);joint=robot.find(f"joint[@name='{key}']")
            link=robot.find(f"link[@name='{tag}_link{i}']")
            spot=joint.find('origin')
            read=lambda e:np.fromstring(e.get('xyz'),sep=' ')
            assert joint.get('type')=='prismatic' and np.all(np.fromstring(spot.get('rpy'),sep=' ')==0)
            mo=link.find('collision/origin')
            assert np.all(read(mo)==0)and np.all(np.fromstring(mo.get('rpy'),sep=' ')==0)
            mesh=link.find('collision/geometry/mesh')
            name=mesh.get('filename');assert name.endswith(f'link{i}.STL')and not mesh.get('scale')
            vertices=stl(arm.load_bytes(root/'urdf'/name,digest[i-7]))
            xyz=read(spot)+vertices+(-.01+.055*.51)*read(joint.find('axis'))
            # Pinch frame +x points down, jaw opening along ±y, tangential dimension z.
            mark=xyz-np.array([arm.PAD,0.,0.])
            end=mark[mark[:,0]>=-.012]
            assert len(end)>=6
            lower=np.min(end,axis=0);upper=np.max(end,axis=0)
            sides.append(dict(lo=lower,hi=upper,n=len(end)))
        boxes.append(sides)
    return boxes

def padcheck(cloud,valid,mid,pos,heading,height,sign,bounds):
    axis=heading*sign;cross=np.array([-axis[1],axis[0]])
    diff=cloud[valid,:2]-pos
    along=diff@axis;lat=diff@cross;z=cloud[valid,2]
    def band(lo,hi):
        j=(along>=lo)&(along<hi)&(abs(lat)<=.011)
        return dict(n=int(j.sum()),high=int((z[j]>=height-.010).sum()),low=int((z[j]<=height-.018).sum()))
    window=[band(x,y)for x,y in ((-.028,-.018),(-.018,-.008),(-.008,.008),(.008,.018),(.018,.028),(.038,.058))]
    verified=all(window[i]['n']>=8 and window[i]['n']==window[i]['low'] for i in (0,1,3,4))
    verified&=window[2]['high']>=8 and window[-1]['high']>=8
    high=(abs(along)<.008)&(abs(lat)<.011)&(z>=height-.01)
    bins=np.histogram(lat[high],bins=np.linspace(-.011,.011,5))[0]
    verified&=min(bins)>0
    reports=[]
    # CAD y and z are both mirrored by the published gripper convention.
    # Test both signs so the orientation choice cannot mask an obstruction.
    for j,pad in enumerate(bounds):
        lo,hi=pad['lo'],pad['hi']
        a=np.sort(np.abs([lo[1],hi[1]]))
        b=max(abs(lo[2]),abs(hi[2]))
        for direction in (-1,1):
            near=(direction*along>=a[0]-.001)&(direction*along<=a[1]+.001)&(abs(lat)<=b+.001)
            blocked=near&(z>height-.003-hi[0]-.002)
            mask=near&(z<=height-.018)
            report=dict(jaw=j,outward=direction<0,n=int(near.sum()),blocked=int(blocked.sum()),low=int(mask.sum()),hole_mm=None)
            if mask.any():
                xx,yy=np.meshgrid(np.linspace(a[0],a[1],5)*direction,np.linspace(-b,b,7))
                tree=cKDTree(np.column_stack((along[mask],lat[mask])))
                dist=tree.query(np.column_stack((xx.ravel(),yy.ravel())))[0].max()
                report['hole_mm']=round(1000*float(dist),3)
            report['ok']=report['low']>=8 and not report['blocked'] and report['hole_mm'] is not None and report['hole_mm']<=5.
            verified&=report['ok']
            reports.append(report)
    return dict(check=bool(verified),slabs=window,span_bins=bins.tolist(),projection=reports)

def locate(obs,bounds):
    cloud,valid=crop(obs.camera,(0,0,1000,1000))
    z=cloud[:,:,2]-obs.table_z;visible=valid&(z>.003)&(z<.235)
    mask=cv2.morphologyEx(visible.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    options=[];tests=[]
    for k in range(1,n):
        x,y,w,h,count=map(int,stats[k]);m=visible&(labels==k)
        if count<80 or x<2 or y<2 or x+w>318 or y+h>238 or m.sum()<80:continue
        pts=cloud[m];center=np.mean(pts[:,:2],axis=0)
        _,axes=np.linalg.eigh(np.cov(pts[:,:2].T));t=axes[:,1]
        if t[0]<0:t=-t
        nrm=np.array([-t[1],t[0]])
        a,b=(pts[:,:2]-center)@t,(pts[:,:2]-center)@nrm
        low,high=np.quantile(a,[.005,.995]);span=high-low;thick=np.ptp(np.quantile(b,[.02,.98]))
        if t[0]<.53 or not .175<span<.39 or not .085<thick<.265 or span<1.19*thick:continue
        top=np.quantile(pts[:,2],.91)-obs.table_z
        if not .055<top<.22:continue
        diag=dict(box=[x,y,x+w,y+h],faces=[],admitted=False)
        tests.append(diag);reach=[]
        for sign,edge in [(-1,low),(1,high)]:
            g=((a-edge)*sign>-.009)&(pts[:,2]>obs.table_z+.034)
            if g.sum()<8 or np.ptp(b[g])<.022 or np.ptp(pts[g,2])>.040:break
            xy=center+t*np.median(a[g])+nrm*np.mean(np.quantile(b[g],[.04,.96]))
            reach.append(np.r_[xy,np.median(pts[g,2])-.003])
        if len(reach)!=2:diag['rejected']='band';continue
        p,q=reach
        if p[0]+.092>q[0]or abs(p[2]-q[2])>.012 or not .118<=np.linalg.norm(p-q)<.4:diag['rejected']='spacing';continue
        if (q-p)[:2]@(obs.arms['right'].xyz-obs.arms['left'].xyz)[:2]<0:diag['rejected']='side';continue
        obstacles=cloud[valid&~m&(z>.015)]
        if any(np.any((np.linalg.norm(obstacles[:,:2]-e[:2],axis=1)<.072)&(obstacles[:,2]>e[2]-.018))for e in reach):
            diag['rejected']='obstacle';continue
        vec=(q-p)[:2];vec/=np.linalg.norm(vec)
        for ii,(e,direction)in enumerate(zip(reach,(1,-1))):
            diag['faces'].append(padcheck(cloud,valid,center,e[:2],vec,e[2]+.003,direction,bounds[ii]))
        if not all(f['check']for f in diag['faces']):diag['rejected']='finger sweep';continue
        yaw=float(np.arctan2(vec[1],vec[0])+np.pi/2)
        cap=float(np.quantile(pts[:,2],.995));diag['admitted']=True
        options.append(paired.Grips(p,q,yaw,.51,max(max(p[2],q[2])+.07,cap+.07),.115,m.copy()))
    return options,tests

from unittest.mock import patch as temporary
from time import perf_counter

def shaft_options(obs,original,log):
    cloud,good=crop(obs.camera,(0,0,1000,1000))
    z=cloud[:,:,2]-obs.table_z
    valid=good&(z>.003)&(z<.080)
    labels=cv2.morphologyEx(valid.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lab,stats,_=cv2.connectedComponentsWithStats(labels,8)
    options=[]
    for idx in range(1,n):
        x,y,w,h,count=map(int,stats[idx])
        if count<80 or x<2 or y<2 or x+w>318 or y+h>238 or np.sum(valid&(lab==idx))<80:continue
        box=[round(1000*v/d)for v,d in zip((x,y,x+w,y+h),(320,240,320,240))]
        item=dict(box=box,ok=False)
        log.append(item)
        try:proposal=original(obs,'shaft',box)
        except PlanningError as err:item['rejected']=str(err)
        else:
            item['ok']=True
            options.append(proposal)
    return options

def wrap(base):
    def wrapped(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
        original=paired.candidate
        record=dict(activated=False,recovered=False,seen=0)
        def candidate(frame,kind,src):
            record['seen']+=1
            try:return original(frame,kind,src)
            except PlanningError as err:
                if str(err)!='truncated visual source' or env.steps or record['seen']!=1:raise
                role=paired.request(frame.instruction)
                if not role or role[0]!=kind or kind not in ('shaft','handles'):raise
                if kind=='handles':
                    from scripts.twin_table import intent
                    task=intent(frame.instruction)
                    if task and task.receiver=='pot'and task.source!='pot':raise
                start=perf_counter()
                record.update(activated=True,kind=kind,reason=str(err),proposals=[])
                try:
                    if kind=='shaft':options=shaft_options(frame,original,record['proposals'])
                    else:
                        if 'RTROOT'not in os.environ:os.environ['RTROOT']=os.environ['ROBOTWIN_ROOT']
                        options,record['proposals']=locate(frame,pads())
                    record['count']=len(options)
                    if len(options)!=1:raise PlanningError('no unique complete geometry after boundary rejection') from err
                    record['recovered']=True
                    return options[0]
                finally:record['elapsed_ms']=1000*(perf_counter()-start)
        with temporary.object(paired,'candidate',candidate):
            out=base(env,obs,planner,mode,max_plans,save_frame)
        out['dual743']=record
        return out
    return wrapped

