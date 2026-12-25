import numpy as np
import cv2
from scipy.spatial import cKDTree
cv2.setNumThreads(1)

def world(v):
 z=v['depth']
 k=v['K'];t=v['T'];yy,xx=np.indices(z.shape,dtype=float)
 cam=np.stack(((xx-k[0,2])/k[0,0],(yy-k[1,2])/k[1,1],np.ones_like(z)),axis=-1)*z[...,None]
 return 1000*(cam@t[:3,:3].T+t[:3,3])

def surfaces(p,d):
 z=p[...,2];valid=np.isfinite(p).all(-1)&(d>.1)&(d<2.)
 kern=np.ones((3,3),np.uint8)
 layer=np.where(valid,z,-10.)
 smooth=(cv2.dilate(layer,kern)-cv2.erode(layer,kern)<5)&(cv2.erode(valid.astype(np.uint8),kern)>0)
 levels=smooth&(z>500)&(z<2050)
 patches=[]
 while levels.sum()>=32:
  zz=z[levels]
  bins=np.unique((zz/3).round(),return_counts=True)
  top=bins[0][bins[1].argmax()]*3
  if bins[1].max()<16:break
  ring=levels&(np.abs(z-top)<4.)
  levels&=np.abs(z-top)>=7.
  n,labels,stats,_=cv2.connectedComponentsWithStats(ring.astype(np.uint8))
  for j in range(1,n):
   if stats[j,-1]<32:continue
   m=labels==j
   points=p[m]
   center,span,_=cv2.minAreaRect(points[:,:2].astype(np.float32))
   width,length=sorted(span)
   if width<22 or length<70:continue
   lower=float(np.median(points[:,2]))
   patches.append((dict(n=int(m.sum()),z=round(lower,2),span=np.round([width,length]).astype(int).tolist(),center=np.round(center).astype(int).tolist(),rect=stats[j,:4].tolist()),m))
 return sorted(patches,key=lambda a:-a[0]['n']),valid,smooth

from scipy.spatial import cKDTree
def landing(p,valid,top):
    props,mask=top
    if min(props['span'])<100:return None
    u=p[mask,:2]
    low=u.min(0);high=u.max(0)
    if np.min(high-low)<100:return None
    centers=np.stack(np.meshgrid(*(np.arange(a+50,b-50+1.,12.)for a,b in zip(low,high))),-1).reshape(-1,2)
    if not len(centers):return None
    ring=np.arange(16)*np.pi/8
    samples=np.vstack([np.array([[0.,0.]]),*[r*np.column_stack([np.cos(ring),np.sin(ring)])for r in [12,24,36,50]]])
    distances=cKDTree(u).query(centers[:,None,:]+samples[None,:,:])[0].max(axis=1)
    # Reject any visible point in the padded placement column.
    high_mask=valid&(p[...,2]>props['z']+6)&(p[...,2]<props['z']+175)
    if high_mask.any():
        near=cKDTree(p[high_mask,:2]).query(centers)[0]
        distances[near<65]=np.inf
    if not np.isfinite(distances).any()or distances.min()>8:return None
    j=distances.argmin()
    return dict(center=np.rint(centers[j]).astype(int).tolist(),max_gap=round(float(distances[j]),2))

def raised(v,p,valid,top):
    props,mask=top
    u=p[mask,:2]
    d=p[...,2]-props['z']
    above=valid&(d>9)&(d<200)
    support=cKDTree(u)
    if above.any():above[above]=support.query(p[above,:2])[0]<52
    n,l,stats,_=cv2.connectedComponentsWithStats(above.astype('uint8'))
    out=[]
    for j in range(1,n):
        if stats[j,-1]<18:continue
        shape=l==j
        body=p[shape]
        center,span,angle=cv2.minAreaRect(np.float32(body[:,:2]));w,b=sorted(span)
        if not(12<=w<=175 and 20<=b<=275):continue
        offsets=u-np.array(center);near=offsets[np.linalg.norm(offsets,axis=1)<155]
        theta=np.floor(np.arctan2(near[:,1],near[:,0])*4/np.pi).astype(int)%8
        nsec=int((np.bincount(theta,minlength=8)>=4).sum())
        x,y,h,k=stats[j,:4]
        edge=min(x,y)<1 or x+h>=v['depth'].shape[1]or y+k>=v['depth'].shape[0]
        out.append(dict(area=len(body),span=np.rint([w,b]).astype(int).tolist(),xy=np.rint(center).astype(int).tolist(),
            height=np.rint(np.percentile(d[shape],[10,50,90])).astype(int).tolist(),rgb=np.rint(np.median(v['rgb'][shape],axis=0)).astype(int).tolist(),
            box=stats[j,:4].tolist(),sectors=nsec,frame=bool(edge),proposed=bool(nsec>=4 and not edge)))
    return sorted(out,key=lambda q:-q['area'])

def assess(v):
    p=world(v);surfs,valid,_=surfaces(p,v['depth'])
    camera_z=float(v['T'][2,3]*1000)
    surfaces_z=[q[0]for q in surfs]
    trial=dict(cam_z=round(camera_z,2),adapter=round(float(v['table_z'])*1000,2),surfaces=surfaces_z)
    tables=[q for q in surfs if 800<=q[0]['z']<=1050 and q[0]['span'][0]>=220 and q[0]['span'][1]>=330 and q[0]['z']+10<camera_z]
    if not tables:return dict(trial,reason='no visible table')
    table=tables[0]
    base=table[0]['z']
    upper=[]
    for b in surfs:
        if not 180<=b[0]['z']-base<=900:continue
        above=b[0]['z']+10<camera_z
        upper.append(dict(z=b[0]['z'],span=b[0]['span'],view='above'if above else 'below',free=landing(p,valid,b) if above else None))
    return dict(trial,reason='measured',table=base,raised=raised(v,p,valid,table),upper=upper)

import numpy as np,hashlib,json,sys
from pathlib import Path
from scipy.spatial import ConvexHull,cKDTree
def guard_module(root,shape):
 def source(name,sig):
  text=(root/name).read_bytes();assert hashlib.sha256(text).hexdigest()==sig
  return text.decode()
 assert hashlib.sha256((root/'nominal445.json').read_bytes()).hexdigest()=='5edaa84990934c8da7b5b137b59f147bfc06fa79cdb9b84a63f53bf455b18740'
 code=source('palms445.py','285bfd3b54b02edfa4a93af074142ccc7d5842567a6a9aa3c83f22ccc94ff141')
 scope={'__file__':str(root/'palms445.py'),'Path':Path,'json':json,'np':np,'ConvexHull':ConvexHull,'PlanningError':ValueError}
 exec(code[code.index('def vertices'):code.index('def guard(')],scope)
 return scope['screen']
shape={"eq": [[0.0, -1.0, 0.15211152768135072], [-0.9980345593077743, 0.06266592716410281, -0.15056579942153603], [-0.9586676390320256, 0.28452830768266607, -0.1920510187784134], [-0.8247821802204847, 0.5654505771424626, -0.23695942708978326], [-0.0, 1.0, -0.28518089389801027], [-0.049575540380276895, 0.9987703769115319, -0.2859273373728159], [-0.43669008274520793, 0.8996120117205991, -0.26965487049453407], [-0.38677960947307516, 0.9221721822392255, -0.2743117281169232], [0.9980345593077743, 0.06266592716410281, -0.15056579942153603], [0.9586676390320256, 0.28452830768266607, -0.1920510187784134], [0.6670536024952264, 0.7450097257070812, -0.25923050280619747], [0.8247821802204847, 0.5654505771424626, -0.23695942708978326], [0.049575540380276895, 0.9987703769115319, -0.2859273373728159], [0.38677960947307516, 0.9221721822392255, -0.2743117281169232], [0.4641783026111512, 0.8857417814380387, -0.269443022454519], [0.43669008274520793, 0.8996120117205991, -0.26965487049453407], [-0.9859105242604084, -0.16727354289476487, -0.10242172828960802], [-0.867645514591354, -0.4971833273647705, -0.024664030410630255], [-0.07744105563717771, -0.9969969322429231, 0.14818418035111058], [-0.06529094098931065, -0.9978662701107451, 0.14889233267645274], [0.9859105242604084, -0.16727354289476487, -0.10242172828960802], [0.867645514591354, -0.4971833273647705, -0.024664030410630255], [0.5722753367533326, -0.8200615458268115, 0.06785370515473786], [0.7232267865904495, -0.6906106103717583, 0.027822210459437044], [0.06529094098931065, -0.9978662701107451, 0.14889233267645274], [0.07744105563717771, -0.9969969322429231, 0.14818418035111058], [0.4446807971611172, -0.8956891138314416, 0.09466375303235], [0.3636184177676271, -0.9315479838742432, 0.10934717108149813], [-0.4641783026111512, 0.8857417814380387, -0.269443022454519], [-0.6670536024952264, 0.7450097257070812, -0.25923050280619747], [-0.3636184177676271, -0.9315479838742432, 0.10934717108149813], [-0.4446807971611172, -0.8956891138314416, 0.09466375303235], [-0.7232267865904495, -0.6906106103717583, 0.027822210459437044], [-0.5722753367533326, -0.8200615458268115, 0.06785370515473786]], "zm": 0.2186462107896805, "rm": 0.1392514380224778}

screen=guard_module(Path(__file__).resolve().parent,shape)
from scipy.spatial.transform import Rotation
def orientation(yaw,angle):
 x=np.array([-np.sin(yaw),np.cos(yaw),0.])
 y=np.array([np.cos(yaw),np.sin(yaw),0.]);u=np.array([0.,0.,-1.])
 return Rotation.from_rotvec(-x*np.radians(angle)).as_matrix()@np.stack((x,y,u),axis=1)

def support_slots(points,rad):
    u=points[:,:2]
    low=u.min(0);high=u.max(0)
    if np.min(high-low)<2*rad:return np.empty((0,2)),np.empty(0)
    grid=np.stack(np.meshgrid(*(np.arange(a+rad,b-rad+.0001,.012)for a,b in zip(low,high))),-1).reshape(-1,2)
    angle=np.pi*np.arange(32)/16
    circ=np.column_stack([np.cos(angle),np.sin(angle)])
    samples=np.vstack([circ*r for r in np.linspace(0.,rad,1+int(np.ceil(rad/.007)))])
    dist=cKDTree(u).query(grid[:,None,:]+samples[None,:,:])[0].max(axis=1)
    return grid[dist<=.008],dist[dist<=.008]

def clear_volume(cloud,a,b,rad,height):
    # A vertically upright object moves by one axis at a time.
    if np.linalg.norm((b-a)[:2])<1e-9:
        xmin=min(a[2],b[2]);xmax=max(a[2],b[2])
        keep=(cloud[:,2]>xmin+.004)&(cloud[:,2]<xmax+height+.005)
        gap=np.linalg.norm(cloud[keep,:2]-a[:2],axis=1)-rad
    else:
        assert abs(b[2]-a[2])<1e-8
        keep=(cloud[:,2]>a[2]-.005)&(cloud[:,2]<a[2]+height+.005)
        pts=cloud[keep,:2];d=(b-a)[:2]
        t=np.clip((pts-a[:2])@d/(d@d),0.,1.)
        gap=np.linalg.norm(pts-a[:2]-t[:,None]*d,axis=1)-rad
    return [int(np.count_nonzero(gap<0)),round(float(gap.min()*1000),2)if len(gap)else None]

def hand_clear(cloud,a,b,r):
    z=-r[:,2];shape_eq=np.asarray(shape['eq'])
    free=np.linalg.norm(b-a)
    q=cloud[(np.linalg.norm(cloud-(a+b)*.5,axis=1)<free*.5+.5)]
    k=cKDTree(q)
    for n,t in enumerate(np.linspace(0.,1.,1+int(np.ceil(free/.005)))):
        wrist=a+t*(b-a)
        idx=k.query_ball_point(wrist+shape['zm']*z,shape['rm']+.0105)
        if not idx:continue
        arm=q[idx]-wrist
        h=arm@z;radial=np.linalg.norm(arm-h[:,None]*z,axis=1)
        if np.any((np.c_[radial,h]@shape_eq[:,:2].T+shape_eq[:,2]).max(1)<.0105):return dict(reason='wrist',station=n)
    for sig in (1,-1):
        R=r*np.array([sig,sig,1.])
        for i,mesh in enumerate(screen.__globals__['vertices']()):
            vertices=mesh@R.T
            if i:
                inward=np.sign(np.median(mesh[:,0]))*.04*R[:,0]
                vertices=np.vstack([vertices,vertices-inward])
            hull=np.vstack([vertices+a,vertices+b])
            eq=ConvexHull(hull).equations
            mask=np.all((q>=hull.min(0)-.015)&(q<=hull.max(0)+.015),axis=1)
            if mask.any() and (q[mask]@eq[:,:3].T+eq[:,3]).max(1).min()<.005:return dict(reason='hand',mesh=i)
    return dict(reason='passes local geometry')

def open_clear(cloud,a,b,r):
    z=-r[:,2];shape_eq=np.asarray(shape['eq'])
    free=np.linalg.norm(b-a)
    q=cloud[(np.linalg.norm(cloud-(a+b)*.5,axis=1)<free*.5+.5)]
    k=cKDTree(q)
    for n,t in enumerate(np.linspace(0.,1.,1+int(np.ceil(free/.005)))):
        wrist=a+t*(b-a)
        idx=k.query_ball_point(wrist+shape['zm']*z,shape['rm']+.0105)
        if not idx:continue
        arm=q[idx]-wrist
        h=arm@z;radial=np.linalg.norm(arm-h[:,None]*z,axis=1)
        if np.any((np.c_[radial,h]@shape_eq[:,:2].T+shape_eq[:,2]).max(1)<.0105):return dict(reason='wrist',station=n)
    for sig in (1,-1):
        R=r*np.array([sig,sig,1.])
        for i,mesh in enumerate(screen.__globals__['vertices']()):
            vertices=mesh@R.T
            if False:
                inward=np.sign(np.median(mesh[:,0]))*.04*R[:,0]
                vertices=np.vstack([vertices,vertices-inward])
            hull=np.vstack([vertices+a,vertices+b])
            eq=ConvexHull(hull).equations
            mask=np.all((q>=hull.min(0)-.015)&(q<=hull.max(0)+.015),axis=1)
            if mask.any() and (q[mask]@eq[:,:3].T+eq[:,3]).max(1).min()<.005:return dict(reason='hand',mesh=i)
    return dict(reason='passes local geometry')

def leg(x,p,plane,slots,zoff,change,turn,axis,pts,slotids):
    uv=p[plane,:2]*.001
    center,dims,angle=cv2.minAreaRect(np.float32(uv))
    a=np.deg2rad(angle)
    axes=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    direction=np.asarray(center)-zoff[:2]
    k=axes[(abs(axes@direction)).argmax()]
    normal=k*np.sign(k@direction)
    front=(uv@normal).min()
    idx=slotids[np.argmin(slots[slotids]@normal)]
    dest=np.r_[slots[idx],.025]
    gap=slots[idx]@normal-front
    start=dest-np.r_[normal*(gap+.12),0.]
    drop=dest-[0.,0.,.019]
    action=turn@np.r_[x['offset'],x['tip']]
    anchor=start+action;mid=dest+action;place=drop+action
    R=turn@axis
    volume=[clear_volume(pts,u,w,x['radius'],x['height'])for u,w in ((start,dest),(dest,drop))]
    hand=[hand_clear(pts,u,w,R)for u,w in ((anchor,mid),(mid,place))]
    withdraw=[open_clear(pts,u,w,R)for u,w in ((place,mid),(mid,anchor))]
    return dict(yaw=change,front_normal=normal.tolist(),distance=round(float(gap)*1000,2),index=int(idx),
            slot=slots[idx].tolist(),volume=volume,hand=hand,withdraw=withdraw,
            eligible=bool(not any(c[0]for c in volume)and all(z['reason']=='passes local geometry'for z in hand+withdraw)))

def sweep(v,start,base,yaw):
 p=world(v)*.001
 valid=np.isfinite(p).all(-1)&(v['depth']>.1)&(v['depth']<2.5)
 a=p[valid]-start
 a=a[np.linalg.norm(a,axis=1)<.56]
 shape_eq=np.asarray(shape['eq']);verts=screen.__globals__['vertices']()
 tests=[]
 for d in (0.,90.,-90.):
  for ang in (30.,40.,48.):
   r=orientation(yaw+np.deg2rad(d),ang);z=-r[:,2]
   h=a@z
   close=np.abs(h-(shape['zm']+.05))<shape['rm']+.0605
   idx=np.where(close&(np.linalg.norm(a-h[:,None]*z,axis=1)<shape['rm']+.0105))[0]
   overhead=0;rad=np.linalg.norm(a[idx]-h[idx,None]*z,axis=1)
   for step in np.linspace(0,.1,21):
    test=np.stack([rad,h[idx]-step],axis=1)
    if len(test) and np.any((test@shape_eq[:,:2].T+shape_eq[:,2]).max(1)<.0105):overhead+=1
   gaps=[];base_gap=1.
   for sig in (1,-1):
    U=r*np.array([sig,sig,1.])
    for mesh in verts:
     q=mesh@U.T
     base_gap=min(base_gap,q[:,2].min()+start[2]-base)
     hull=np.vstack([q,q+.1*z])
     eq=ConvexHull(hull).equations
     pts=a[np.all((a>=hull.min(0)-.025)&(a<=hull.max(0)+.025),axis=1)]
     gaps.append(float((pts@eq[:,:3].T+eq[:,3]).max(1).min())if len(pts)else .025)
   tests.append(dict(yaw=d,angle=ang,wrist=overhead,gap=round(min(gaps)*1e3,2),floor=round(float(base_gap)*1e3,2),ok=bool(not overhead and min(gaps)>=.005 and base_gap>=.005)))
 return tests

def arc(pts):
    p=np.asarray(pts)
    q=p[:,:2].mean(0);v=p[:,:2]-q
    x=np.linalg.lstsq(np.c_[2*v,np.ones(len(v))],np.sum(v*v,axis=1),rcond=None)
    if x[2]<3:return None
    center=q+x[0][:2]
    r=np.sqrt(max(x[0][2]+x[0][:2]@x[0][:2],0.))
    err=np.abs(np.linalg.norm(p[:,:2]-center,axis=1)-r)
    az=np.sort(np.rad2deg(np.arctan2(*(p[:,:2]-center).T[::-1])))
    gaps=np.sort(np.diff(np.r_[az,az[0]+360]))
    coverage=360-gaps[-1];hole=gaps[-2]
    bad=float(np.quantile(err,.9));span=np.ptp(p[:,2])
    masks=[p[:,2]<=p[:,2].mean(),p[:,2]>p[:,2].mean()]
    scatter=max(float(np.median(err[k]))if k.any()else 1e6 for k in masks)
    keep=9<=r<=33 and bad<=3.5 and scatter<=3.5 and span>=30 and hole<=40 and coverage>=80
    return dict(radius=round(float(r),2),center=center.tolist(),span=round(float(span),2),coverage=round(float(coverage),1),hole=round(float(hole),1),
        resid=round(bad,2),scatter=round(scatter,2),ok=bool(keep),n=len(p))

def search(v):
    s=assess(v)
    if s['reason']!='measured':return dict(reason=s['reason'])
    p=world(v)
    valid=np.isfinite(p).all(-1)&(v['depth']>.1)&(v['depth']<2.)
    sections=[];z=s['table']
    for item in s['raised']:
        if not item['proposed']or item['height'][-1]<100:continue
        xy=np.array(item['xy'])
        use=p[valid&(np.linalg.norm(p[:,:,:2]-xy,axis=-1)<=66)&(p[:,:,2]>z+9)&(p[:,:,2]<z+380)]
        out=dict(seed_xy=xy.tolist(),area=int(len(use)),samples=[]);sections.append(out)
        if len(use)<20:continue
        out['measured_height']=round(float(use[:,2].max()-z),2)
        for h in range(50,331,20):
            pts=use[abs(use[:,2]-z-h)<=20]
            if len(pts)<20:continue
            fit=arc(pts)
            if fit is None:continue
            fit['h']=h
            if fit['ok']:
                loc=np.array(fit['center']+[z+h])*.001
                v1=loc[:2]-v['T'][:2,3]
                yaw=np.arctan2(v1[1],v1[0])
                fit['clear']=sweep(v,loc,z*.001,yaw)
            out['samples'].append(fit)
    return dict(reason='trial'if sections else 'no tall proposal',objects=sections)

from pathlib import Path
import json,hashlib
def tilt(v,start,base,end,yaw):
 p=world(v)*.001
 cloud=p[np.isfinite(p).all(-1)&(v['depth']>.1)&(v['depth']<2.5)]
 motion=end-start[2]
 zvec=np.linspace(0,motion,1+int(np.ceil(motion/.005)))[:,None]
 a=cloud-start
 a=a[(np.linalg.norm(a[:,:2],axis=1)<.360)&(a[:,2]>-.2)&(a[:,2]<motion+.45)]
 shape_eq=np.asarray(shape['eq']);verts=screen.__globals__['vertices']()
 result=[]
 for angle in (0,-15,15,-30,30):
  r=orientation(yaw,angle)
  z=-r[:,2]
  o=shape['zm']*z
  xy=(a[:,:2]-o[:2]);radial=np.einsum('ij,ij->i',xy,xy)
  b=a[radial<(shape['rm']+.0105)**2]
  overhead=0;zs=[];witness=np.zeros(len(b),bool)
  for step in zvec[:,0]:
   use=np.where(np.abs(b[:,2]-o[2]-step)<shape['rm']+.0105)[0]
   pts=b[use]-[0.,0.,step]
   h=pts@z
   test=np.column_stack([np.linalg.norm(pts-h[:,None]*z,axis=1),h])
   hits=(test@shape_eq[:,:2].T+shape_eq[:,2]).max(1)<.0105
   if np.any(hits):
    overhead+=1;witness[use[hits]]=True;zs.append(round(float(step)*1000,1))
  gaps=[[],[],[]];bottom=[]
  for sign in (1,-1):
   U=r*np.array([sign,sign,1.])
   for j,s in enumerate(verts):
    q=s@U.T
    bottom.append(float(q[:,2].min()+start[2]-base))
    hull=np.vstack((q,q+[0.,0.,motion]))
    eq=ConvexHull(hull).equations
    pts=a[np.all((a>=hull.min(0)-.025)&(a<=hull.max(0)+.025),axis=1)]
    gaps[j].append(float((pts@eq[:,:3].T+eq[:,3]).max(1).min())if len(pts)else .025)
  mm=np.round([min(k)*1000 for k in gaps],2)
  item=dict(angle=angle,wrist=overhead,hand=mm.tolist(),floor=round(min(bottom)*1000,2),ok=bool(not overhead and min(min(k)for k in gaps)>=.005 and min(bottom)>=.005))
  if overhead:item.update(range=[zs[0],zs[-1]],block_rel_mm=np.rint(1e3*np.median(b[witness],axis=0)).astype(int).tolist())
  result.append(item)
 return result

import numpy as np
from scipy.spatial import cKDTree
import cv2
def low_profile(body,base):
    center=body[:,:2].mean(0)
    ev,V=np.linalg.eigh(np.cov(body[:,:2].T))
    if ev[0]<1e-8 or ev[1]<1.25*ev[0]:return dict(reason='unstable axis')
    u=V[:,-1]
    if u@np.ones(2)<0:u=-u
    tangent=np.array([-u[1],u[0]])
    axial=(body[:,:2]-center)@u
    across=(body[:,:2]-center)@tangent
    rec=dict(reason='sampled',yaw=float(np.arctan2(u[1],u[0])),stations=[])
    for q in (-.3,-.15,0.,.15,.3):
        height=0.
        long=np.min(axial)+(.5+q)*np.ptp(axial)
        region=np.abs(axial-long)<=12.
        row=dict(q=q,n=int(region.sum()))
        rec['stations'].append(row)
        if row['n']<8:row['why']='sparse';continue
        patch=across[region]
        width=np.ptp(patch)
        cap=np.quantile(body[region,2],.90)-base
        z=max(17.,.55*cap)
        xy=center+long*u+tangent*(patch.min()+patch.max())*.5
        row.update(width=round(float(width),2),cap=round(float(cap),2),pose=[*xy,base+z])
        if not 7<=width<=56:row['why']='width';continue
        if cap-z<6.:row['why']='depth';continue
        if np.linalg.norm(body[:,:2]-xy,axis=1).min()>15:row['why']='unseen pinch';continue
        row['why']='proposal'
    return rec

def low_search(v):
    trial=assess(v)
    if trial['reason']!='measured':return dict(reason=trial['reason'])
    candidates=[k for k in trial['raised'] if k['proposed'] and k['sectors']>=6 and 23<=k['height'][-1]<=90 and 45<=k['span'][1]<=180]
    if len(candidates)!=1:return dict(reason='candidate count',n=len(candidates))
    source=candidates[0]
    p=world(v);surfs,valid,_=surfaces(p,v['depth'])
    props,mask=next(s for s in surfs if s[0]['z']==trial['table'] and s[0]['span'][0]>=220 and s[0]['span'][1]>=330)
    support=cKDTree(p[mask,:2])
    z=p[...,2]-trial['table']
    fg=valid&(z>9)&(z<200)
    fg[fg]=support.query(p[fg,:2])[0]<52
    n,l,stats,_=cv2.connectedComponentsWithStats(fg.astype('uint8'))
    ids=[j for j in range(1,n)if stats[j,-1]==source['area']and stats[j,:4].tolist()==source['box']]
    if len(ids)!=1:return dict(reason='ambiguous segmentation')
    body=p[l==ids[0]]
    out=low_profile(body,trial['table'])
    out['source']=source
    for item in out.get('stations',[]):
        if item['why']=='proposal':
            goal=np.array(item['pose'])*.001
            item['check']=tilt(v,goal,trial['table']*.001,goal[2]+.12,out['yaw'])
    return out

def review(v,unused):
    r=assess(v);tall=search(v);low=low_search(v)
    record=dict(tall=hashlib.sha256(json.dumps(tall,sort_keys=True,default=lambda z:z.item()).encode()).hexdigest(),
      low=hashlib.sha256(json.dumps(low,sort_keys=True,default=lambda z:z.item()).encode()).hexdigest(),proposals=[])
    if r['reason']!='measured':return record
    p=world(v)
    surf,valid,_=surfaces(p,v['depth'])
    pc=p[valid]*.001
    top=r['table']*.001
    offers=[]
    for o in tall.get('objects',[]):
        for fit in o['samples']:
            if not fit['ok']:continue
            pt=np.r_[fit['center'],r['table']]*.001
            delta=pc-pt
            use=(np.linalg.norm(delta[:,:2],axis=1)<=.066)&(delta[:,2]>.009)&(delta[:,2]<.38)
            offers.append(('tall',pt,pt+[0.,0.,fit['h']*.001],use))
    if low.get('stations'):
        source=low['source']
        props,m=next(q for q in surf if q[0]['z']==r['table'] and q[0]['span'][0]>=220 and q[0]['span'][1]>=330)
        fg=valid&(p[...,2]>r['table']+9)&(p[...,2]<r['table']+200)
        fg[fg]=cKDTree(p[m,:2]).query(p[fg,:2])[0]<52
        n,labels,stats,_=cv2.connectedComponentsWithStats(fg.astype('uint8'))
        ids=[i for i in range(1,n)if stats[i,:4].tolist()==source['box']and stats[i,-1]==source['area']]
        assert len(ids)==1
        for u in low['stations']:
            if u['why']=='proposal':offers.append(('low',np.r_[source['xy'],r['table']]*.001,np.array(u['pose'])*.001,labels[valid]==ids[0]))
    for typ,origin,goal,mask in offers:
        q=dict(typ=typ,goal=goal.tolist());record['proposals'].append(q)
        shelves=[s for s in r['upper']if s['free']and s['span'][0]>=250 and s['span'][1]>=330]
        if not shelves:q['reason']='no broad shelf';continue
        shelf=max(shelves,key=lambda s:s['z']if typ=='tall'else s['span'][0]*s['span'][1])
        plane=next(m for props,m in surf if props['z']==shelf['z']and props['span']==shelf['span'])
        table=shelf['z']*.001
        uv=p[plane,:2]*.001
        center,dims,angle=cv2.minAreaRect(np.float32(uv))
        a=np.deg2rad(angle)
        axes=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        direction=np.array(center)-v['T'][:2,3]
        k=axes[np.abs(axes@direction).argmax()]
        normal=k*np.sign(k@direction)
        R=orientation(np.arctan2(normal[1],normal[0]),90)
        assert np.allclose(R[:,2],np.r_[normal,0.])
        part=pc[mask]-origin
        radius=float(np.linalg.norm(part[:,:2],axis=1).max()+.005)
        height=float(part[:,2].max())
        offset=goal-origin
        approach=goal-R[:,2]*.100
        q['approach']=open_clear(pc,approach,goal,R)
        vertices=screen.__globals__['vertices']()
        q['floor_gap']=float(min((m@(R*np.array([s,s,1.])).T)[:,2].min()for m in vertices for s in (1,-1))+offset[2])
        q.update(radius=radius,height=height)
        slots,dist=support_slots(p[plane]*.001,radius)
        points=pc-np.array([0.,0.,table]);tree=cKDTree(points)
        eq=np.array(shape['eq']);z=-R[:,2]
        keep=[]
        for j in range(len(slots)):
            pts=points[np.linalg.norm(points[:,:2]-slots[j],axis=1)<=radius]
            if np.any((pts[:,2]>.006)&(pts[:,2]<height+.03)):continue
            for lift in (.006,.025):
                tip=np.r_[slots[j],lift]+offset
                near=tree.query_ball_point(tip+shape['zm']*z,shape['rm']+.0105)
                if not near:continue
                arm=points[near]-tip;h=arm@z
                test=np.c_[np.linalg.norm(arm-h[:,None]*z,axis=1),h]
                if np.any((test@eq[:,:2].T+eq[:,2]).max(1)<.0105):break
            else:keep.append(j)
        q['support']=len(slots);q['wrist']=len(keep)
        if not keep:q['reason']='no release';continue
        item=dict(offset=offset[:2],tip=offset[2],radius=radius,height=height)
        endpoint=leg(item,p,plane,slots,v['T'][:3,3],0,np.eye(3),R,points,keep)
        q['endpoint']=endpoint
        q['reason']='arrival and approach'if q['approach']['reason']=='passes local geometry'and endpoint['eligible']and q['floor_gap']>=.005 else 'rejected'
    return record

