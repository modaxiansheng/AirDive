"""Fit a visible circular mug rim and a low, backed dispensing shelf from calibrated RGB-D.
No simulator reads, object labels, object poses, or access to the job registry.
"""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import cv2
from scipy.spatial import ConvexHull,cKDTree
from scipy.spatial.transform import Rotation
from airdive.geometry import crop
from airdive.planner import PlanningError
def require(test,msg):
 if not test:raise PlanningError(msg)
def v3(x,z):return np.r_[x,z]
def mm(a):return (np.asarray(a)*1000).round(3).tolist()
def rim(cam,src,box,tb,log):
 p,v=crop(cam,box)
 top=src.top-tb
 require(.032<top<.125,'Unverified mug height')
 pts=p[v&(np.abs(p[:,:,2]-src.top)<.0045),:2]
 require(len(pts)>=20,'Incomplete mug top')
 origin=np.median(pts,axis=0)
 points=pts-origin
 use=np.ones(len(pts),bool)
 for cutoff in [.007,.0045,.0035]:
  q=points[use]
  require(len(q)>=18,'Insufficient rim support')
  a=np.linalg.lstsq(np.c_[2*q,np.ones(len(q))],(q*q).sum(1),rcond=None)[0]
  rad=np.sqrt(max(0.,a[-1]+a[:2]@a[:2]))
  residual=np.abs(np.linalg.norm(points-a[:2],axis=1)-rad)
  use=residual<=cutoff
 centered=points[use]-a[:2];hist=np.histogram(np.arctan2(centered[:,1],centered[:,0]),np.linspace(-np.pi,np.pi,13))[0]
 center=a[:2]+origin
 log.update(rim_n=int(use.sum()),rim_bins=int((hist>0).sum()),radius_mm=mm(rad),cup_height_mm=mm(top),rim_inlier=float(use.mean()))
 require(.028<rad<.055 and use.mean()>=.60 and (hist>0).sum()>=8 and use.sum()>=18,'Ambiguous mug rim')
 require(np.linalg.norm(center-src.xyz[:2])<rad+.017,'Rim outside source')
 return center,rad,top
def shelf(P,v,center,rad,top,log):
 z=P[:,:,2]
 dz=cv2.dilate(z,np.ones((3,3),np.uint8))-cv2.erode(z,np.ones((3,3),np.uint8))
 flat=v&(z>.012)&(z<.12)&(dz<.006)
 n,labels,stats,uv=cv2.connectedComponentsWithStats(flat.astype(np.uint8))
 choices=[];log['supports']=[]
 for k in range(1,n):
  if stats[k,4]<90:continue
  q=P[labels==k];mid=np.median(q,axis=0)
  d=np.linalg.norm(center-mid[:2])
  if not max(.095,rad*2.6)<d<.50:continue
  row=dict(n=len(q),z_mm=mm(mid[2]));log['supports'].append(row)
  _,size,angle=cv2.minAreaRect(np.ascontiguousarray(q[:,:2],dtype=np.float32))
  row['size_mm']=mm(sorted(size))
  if min(size)<max(.075,rad*1.9)or max(size)>.26 or np.quantile(np.abs(q[:,2]-mid[2]),.9)>.005:continue
  diff=P-mid;dist=np.linalg.norm(diff[:,:,:2],axis=-1)
  band=v&(diff[:,:,2]>.026)&(diff[:,:,2]<.099)&(dist<.132)
  wall=diff[band,:2]
  if len(wall)<40:continue
  vec=(mid[:2]-center)/d
  angles=np.deg2rad(angle)+np.arange(4)*np.pi/2
  directions=np.c_[np.cos(angles),np.sin(angles)]
  axes=[]
  for u in directions:
   s=np.array([-u[1],u[0]])
   if u@vec<.58:continue
   side=wall@s;ax=wall@u
   profile=(np.abs(side)<.068)&(ax>.034)&(ax<.115)
   if profile.sum()<35:continue
   back=np.median(ax[profile])
   rigid=profile&(abs(ax-back)<.009)
   if rigid.sum()<30 or np.ptp(side[rigid])<.043:continue
   hood=v&(diff[:,:,2]>.095)&(diff[:,:,2]<.320)&(np.abs(diff[:,:,:2]@s)<.048)&(diff[:,:,:2]@u<back-.010)&(dist<.08)
   if hood.sum()<30:continue
   axes.append((u,back,int(hood.sum())))
  row['axes']=len(axes)
  if len(axes)!=1:continue
  u,back,h=axes[0]
  row.update(hood_n=h,back_mm=mm(back),axis=u.tolist())
  choices.append((mid,q,u,back))
 require(len(choices)==1,'Missing or ambiguous backed shelf')
 return choices[0]
@lru_cache(None)
def mesh():
 data=json.loads(Path(__file__).with_name('tool.json').read_bytes())
 x,y,z=np.array(data['hand']['vertices']).T;hand=np.c_[-y,x,z-.097]
 x,y,z=np.array(data['finger']['vertices']).T;f=np.c_[-y-.001,x,z-.0446]
 pad=np.array([[a,b,c] for a in (-.008,0) for b in (-.008,.008) for c in (-.0116,.0044)])
 f=np.vstack((f,pad))
 return hand,f,f*[-1,-1,1]
def gap(points,mesh):
 mask=((points>=mesh.min(0)-.012)&(points<=mesh.max(0)+.012)).all(1)
 if not mask.any():return .012
 eq=ConvexHull(mesh).equations
 p=points[mask]
 return min(.012,min(np.max(q@eq[:,:3].T+eq[:,3],axis=1).min()for q in np.array_split(p,1+len(p)//512)))
def perceive(obs,src,box,log):
 cam=obs.camera;tb=obs.table_z
 center,rad,top=rim(cam,src,box,tb,log)
 P,v=crop(cam,(0,0,1000,1000));P[:,:,2]-=tb
 mid,q,u,back=shelf(P,v,center,rad,top,log)
 return center,rad,top,mid,q,u,back,P,v
def plan(obs,src,box,log):
 center,rad,top,mid,q,u,back,P,v=perceive(obs,src,box,log)
 # Require actual measured support under the cup, including the footprint.
 R=cKDTree(q[:,:2]);s=np.r_[-u[1],u[0]]
 a=np.linspace(0,np.pi*2,36,endpoint=False)
 ring=np.c_[np.cos(a),np.sin(a)]
 disk=np.vstack([ring*rad,ring*rad*.72,ring*rad*.4,np.zeros((1,2))])
 pc=P[v& (P[:,:,2]>-.02)&(P[:,:,2]<.45)&(np.linalg.norm(P[:,:,:2]-mid[:2],axis=-1)<np.linalg.norm(center-mid[:2])+.24)]
 require(len(pc)>200,'Sparse workspace')
 # Remove only raised mug returns during transit. Keep the table and all fixture points.
 rel=np.linalg.norm(pc[:,:2]-center,axis=1)
 cup=(rel<rad+.026)&(pc[:,2]>.003)&(pc[:,2]<top+.004)
 site=pc[~cup]
 log.update(approaches=[],shelf_center=mid.tolist(),rim_center=center.tolist())
 H,L,F=mesh()
 for delta in [.016,.012,.008]:
  place=mid[:2]-u*delta
  d=R.query(disk+place)[0]
  report=dict(retreat_mm=mm(delta),support90=mm(np.quantile(d,.9)),support_max=mm(d.max()),poses=[])
  log['approaches'].append(report)
  if np.quantile(d,.90)>.010 or d.max()>.015:continue
  # The loaded cup translates at a fixed height until above its support.
  # Verify all observed points against a swept cylinder from the lip to the shelf.
  transit=mid[2]+.013
  entry=place-.095*u
  path=[center,entry,place]
  gaps=[]
  for a,b in zip(path,path[1:]):
   t=np.clip((site[:,:2]-a)@(b-a)/(max(1e-9,(b-a)@(b-a))),0.,1.)
   nearest=a+t[:,None]*(b-a)
   near=np.linalg.norm(site[:,:2]-nearest,axis=1)
   vertical=(site[:,2]>transit-.006)&(site[:,2]<transit+top+.008)
   gaps.append(float(near[vertical].min()-rad)if vertical.any()else .3)
  report['payload_mm']=mm(gaps)
  if min(gaps)<.008:continue
  # Fixed orientation, pinch one lateral rim. Open axially and withdraw above the lip.
  for degrees in [48,46,50,44]:
   pitch=np.deg2rad(degrees)
   rot=Rotation.from_rotvec(-pitch*v3(s,0.)).as_matrix()@np.column_stack((v3(s,0.),v3(u,0.),[0,0,-1.]))
   for sign in [1,-1]:
    p=sign*(rad-.002)*s
    h=top-.003
    pinch=v3(center+p,h)
    coords=np.array([pinch+[0,0,.117],pinch,pinch+[0,0,transit],v3(entry+p,h+transit),v3(place+p,h+transit),v3(place+p,h+mid[2]+.005),v3(place+p,h+mid[2]+.021),v3(entry+p,h+mid[2]+.026)])
    record=dict(degrees=degrees,side=sign)
    report['poses'].append(record)
    # Conservative convex sweeps for both 180-degree-equivalent palm poses.
    palm=np.vstack([H,H*[-1,-1,1]])@rot.T
    fingers=[(f+[s0*.04,0,0])@rot.T for f,s0 in [(L,-1),(F,1)]]
    def hull(mesh,seq):return np.vstack([mesh+pt for pt in seq])
    ap=gap(pc,hull(palm,coords[:2]))
    tr=gap(site,hull(palm,coords[1:]))
    record['palm_mm']=mm([ap,tr])
    if min(ap,tr)<.005:continue
    # Open fingers on approach; full range of jaw motion on the loaded path.
    fg=min(gap(pc,hull(f,coords[:2]))for f in fingers)
    carry=min(gap(site,hull(np.vstack([f,f+vec*.04*v3(s,0)]),coords[1:])) for f,vec in zip(fingers,[1,-1]))
    record['finger_mm']=mm([fg,carry])
    if min(fg,carry)<.005:continue
    # After opening, check the same finger path against an upright translated mug.
    moved=pc[cup]+v3(place-center,mid[2])
    out=min(gap(moved,hull(f,coords[j:j+2])) for f in fingers for j in (5,6))
    record['exit_mm']=mm(out)
    if out<.005:continue
    log['selected']=dict(**record,offset_mm=mm(delta),positions=coords.tolist())
    return coords+[0,0,obs.table_z],np.arctan2(u[1],u[0]),pitch,v3(s,0.)
 raise PlanningError('No tray route with measured clearance')

def controller(fallback,log):
 from functools import partial
 from scripts.kitchen_retry import tilted_action
 from airdive_casa import adapter
 from unittest.mock import patch
 from time import perf_counter
 def finish(self,obs,proposal,approach):
  text=obs.instruction.lower()
  if proposal.action!='pick' or not ('mug' in text and 'under' in text and 'coffee' in text and 'dispenser' in text):
   log['branch']='unmodified';return fallback(self,obs,proposal,approach)
  arm,c,_=approach
  log.update(branch='supported',source=list(proposal.source),destination_hint=list(proposal.destination))
  require(arm=='right','Unsupported arm')
  t=perf_counter()
  try:
   coords,yaw,pitch,axis=plan(obs,c,proposal.source,log)
  finally:log['compute_ms']=(perf_counter()-t)*1000
  log.update(yaw=float(yaw),pitch=float(pitch),axis=axis.tolist(),checkpoints=[])
  action=partial(tilted_action,axis=axis,pitch=pitch)
  def go(n,phase,opening,dwell=0):
   if self.done:return False
   self.move(arm,coords[n],opening,yaw,phase,dwell=dwell,tolerance=.0025)
   a=self.env.proprio()[arm]
   e=float(np.linalg.norm(a.xyz-coords[n]))
   log['checkpoints'].append(dict(phase=phase,error_mm=mm(e),opening=float(a.opening)))
   if self.done:return False
   require(e<.005,'Tracking uncertainty at '+phase)
   if phase=='lift':require(.09<a.opening<.80,'Unverified hold after lift')
   if phase in ('transport','insert','place'):require(.065<a.opening<.80,'Hold indication lost at '+phase)
   return True
  with patch.object(adapter,'action',action):
   for args in [(0,'align',1.,14),(1,'lower',1.),(1,'grasp',0.,12),
                (2,'lift',0.),(3,'transport',0.),(4,'insert',0.),(5,'place',0.),
                (5,'release',1.,12),(6,'clear rim',1.),(7,'retract',1.)]:
    if not go(*args):return
 return finish
