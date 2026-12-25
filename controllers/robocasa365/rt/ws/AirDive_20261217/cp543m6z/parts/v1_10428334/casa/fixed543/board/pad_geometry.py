import numpy as np
import cv2
from scipy.spatial import cKDTree
cv2.setNumThreads(1)

def world(v):
 z=v['depth']
 k=v['K'];t=v['T'];yy,xx=np.indices(z.shape,dtype=float)
 cam=np.stack(((xx-k[0,2])/k[0,0],(yy-k[1,2])/k[1,1],np.ones_like(z)),axis=-1)*z[...,None]
 return 1000*(cam@t[:3,:3].T+t[:3,3])

def components(v):
 p=world(v);z=p[...,2]-1000*v['table_z'];d=v['depth']
 ok=(d>.1)&(d<1.8)&np.isfinite(z)
 flat=np.where(ok,z,-10000.)
 kernel=np.ones((3,3),np.uint8)
 smooth=(cv2.dilate(flat,kernel)-cv2.erode(flat,kernel))<4
 keys=np.where(smooth&(z>=3)&(z<80),np.round(z*.5),-1)
 remain=(keys>0)
 while remain.sum()>45:
  heights=np.bincount(keys[remain].astype(int))
  k=np.argmax(heights)
  ids=ok&(np.abs(z-2*k)<2.5)
  remain&=(np.abs(z-2*k)>=3)
  N,L,s,c=cv2.connectedComponentsWithStats(ids.astype(np.uint8))
  for j in range(1,N):
   x,y,w,h,n=s[j]
   if n<40:continue
   xyz=p[L==j];xy=xyz[:,:2];ctr,a,angle=cv2.minAreaRect(np.array(xy,np.float32))
   right=np.deg2rad(angle)
   yield dict(box=[int(q)for q in [x,y,x+w,y+h]],npix=int(n),xyz=np.r_[ctr,np.median(xyz[:,2])],size=sorted(a),yaw=right if a[0]>a[1]else right+np.pi/2,Z=float(np.median(z[L==j])),rgb=np.median(v['rgb'][L==j],axis=0).astype(int),points=xy)
def brief(d):
 for q in components(d):
  print(q['box'],q['npix'],q['xyz'].round(1).tolist(),np.round(q['size'],1),round(q['Z'],1),round(q['yaw'],2),q['rgb'].tolist())
def station(instruction,d,shift):
 cs=list(components(d))
 def role(c):
  a,b=c['size'];h=c['Z']
  if 41<=a<=75 and 72<=b<=125 and 17<=h<=40 and 1.20<=b/a<=2.3:return 'pad'
  if 155<=a<=295 and 260<=b<=415 and 7<=h<=36 and b/a>1.12:return 'board'
  return 'other'
 lo=instruction.lower()
 if not all(k in lo for k in ['sponge','cutting board','release'])or not any(k in lo for k in ['clean','scrub']):return dict(reason='instruction')
 pads=[q for q in cs if role(q)=='pad']
 boards=[q for q in cs if role(q)=='board']
 if len(pads)!=1 or len(boards)!=1:return dict(reason='ambiguous',pads=len(pads),boards=len(boards))
 a=pads[0];b=boards[0];sp=a['xyz'][:2];dst=b['xyz'][:2];axis=np.array([np.cos(b['yaw']),np.sin(b['yaw'])]);norm=axis[::-1]*[1,-1]
 h=d['hand'][:2]*1000
 # Shifts are measured relative to the board's visible edges.
 if np.any(shift):
  shift=np.asarray(shift)
  if b['size'][0]/2-abs(shift[0])<68. or b['size'][1]/2-abs(shift[1])<min(69.,b['size'][1]/2-74.)+68.:
   return dict(reason='insufficient visible edge')
  dst=dst+norm*shift[0]+axis*shift[1]
 if np.linalg.norm(sp-dst)<95 or np.linalg.norm(h-sp)>465 or np.linalg.norm(h-dst)>525:return dict(reason='reach')
 if np.dot(axis,sp-dst)<0:axis=-axis
 ext=min(69.,b['size'][1]/2-74.)
 if ext<60.:return dict(reason='short')
 pad_tree=cKDTree(a['points']);board_tree=cKDTree(b['points'])
 aperture=pad_tree.query(sp)[0]
 if aperture>9:return dict(reason='unseen center')
 yz=np.mgrid[-ext:ext+1:4.,-1:2:1.].reshape(2,-1).T
 centers=np.arange(-ext,ext+.1,5.)[:,None]*axis+dst
 grid=np.mgrid[-13:14,-13:14].reshape(2,-1).T*5.
 support=grid[np.linalg.norm(grid,axis=1)<=62.]
 gap=board_tree.query((centers[:,None,:]+support[None,:,:]).reshape(-1,2))[0].reshape(len(centers),-1)
 q_min=(gap<9.5).mean(1).min()
 entry=dict(src=sp,center=dst,long_axis=axis,width=a['size'][0],table=float(d['table_z'])*1000,plane=b['xyz'][2],yaw=a['yaw'],height=a['Z'],ext=ext,coverage=q_min,max_blank=gap.max())
 if q_min<.93 or gap.max()>19:return dict(reason='support',**entry)
 # Require continuous visible edge-free space for the descending fingers and during transport.
 p=world(d);z=p[...,2];points=p[(d['depth']>.1)&(d['depth']<2.)&np.isfinite(p).all(-1)]
 within=lambda xy,r:np.linalg.norm(points[:,:2]-xy,axis=1)<r
 start=dst+axis*ext
 def column(path,r,z0,z1):
  block=points[(points[:,2]>z0)&(points[:,2]<z1)]
  return int((cKDTree(path).query(block[:,:2])[0]<r).sum())
 obs=[column([sp],83,a['xyz'][2]+8,b['xyz'][2]+270),column(centers,79,b['xyz'][2]+9,b['xyz'][2]+270),column(np.linspace(sp,start,44),96,b['xyz'][2]+68,b['xyz'][2]+275)]
 entry.update(clearance=obs)
 if any(obs):return dict(reason='clearance',**entry)
 return dict(reason='ready',**entry)


def assign(instruction,d):
 nominal=station(instruction,d,(0,0))
 if nominal['reason']!='support':return nominal
 # A missing patch vetoes the nominal stroke. Do not change length,
 # pressure, source, gripper or distance thresholds. Within the same
 # rectangle, check exact lateral and parallel displacements on a metric grid.
 candidates=[]
 offsets=[(x,y) for x in range(-24,25,12)for y in range(-24,25,12)if x or y]
 for delta in sorted(offsets,key=lambda p:(p[0]**2+p[1]**2,p)):
  q=station(instruction,d,delta)
  if q['reason']!='ready':continue
  if abs(q['ext']-nominal['ext'])>1.e-6 or np.linalg.norm(q['src']-nominal['src'])>.001:continue
  q['retry_shift']=delta
  candidates.append(q)
 if candidates:
  return min(candidates,key=lambda q:(np.linalg.norm(q['retry_shift']),q['max_blank'],-q['coverage'],q['retry_shift']))
 return nominal

def free_return(view,plan):
 dst=plan['center'];e=plan['long_axis'];s=plan['ext'];plane=plan['plane']
 stations=np.linspace(-s,s,1+int(np.ceil(2*s/5.)))[:,None]*e+dst
 p=world(view);d=view['depth']
 upper=p[(d>.1)&(d<2.)&np.isfinite(p).all(-1)&(p[...,2]>plane+9)&(p[...,2]<plane+275)]
 closest=999. if not len(upper)else float(cKDTree(stations).query(upper[:,:2])[0].min())
 if closest<96:return dict(route=False,clearance_mm=closest)
 mesh=np.mgrid[-5:6,-5:6].reshape(2,-1).T*10.
 mesh=mesh[np.linalg.norm(mesh,axis=1)<=50.]
 xy=(stations[:,None,:]+mesh[None,:,:]).reshape(-1,2)
 heights=np.arange(60.,126.,5.)+plane
 xyz=np.c_[np.tile(xy,(len(heights),1)),np.repeat(heights,len(xy))]
 T=view['T'];K=view['K']
 q=(xyz*.001-T[:3,3])@T[:3,:3]
 if not (q[:,2]>.1).all():return dict(route=False,reason='behind')
 pix=(q@K.T);uv=np.rint(pix[:,:2]/pix[:,2:3]).astype(int)
 if not ((uv>=0).all()and (uv[:,0]<d.shape[1]).all()and (uv[:,1]<d.shape[0]).all()):return dict(route=False,reason='outside')
 z=d[uv[:,1],uv[:,0]]
 margin=float(1000*(z-q[:,2]).min())
 valid=bool(np.all((z>.1)&(z<2.)) and np.isfinite(z).all() and margin>=15.)
 return dict(route=valid,clearance_mm=closest,depth_mm=margin if np.isfinite(margin)else None,observed=len(z))
