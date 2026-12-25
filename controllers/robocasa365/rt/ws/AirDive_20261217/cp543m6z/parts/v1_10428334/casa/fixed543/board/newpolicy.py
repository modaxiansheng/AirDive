"""One calibrated shoulder image, metric Cartesian finger commands and proprioceptive compliance."""
from .pad_geometry import assign,free_return
import numpy as np
class Stop(Exception):pass
class NoProgress(Exception):pass
def execute(text,primary,send):
 plan=assign(text,primary)
 if plan['reason']!='ready':return plan
 yaw=float(plan['yaw'])
 a=plan['src']*.001;b=plan['center']*.001;e=plan['long_axis']
 sweep=plan['ext']*.001
 table=plan['table']*.001;board=plan['plane']*.001
 pickup=table+max(.012,min(.017,plan['height']*.0005))
 travel=board+.142
 cur=primary
 log={}
 def issue(xy,z,o,stage):
  nonlocal cur
  goal=np.r_[xy,z]
  if not table+.005<=z<=table+.270 or np.linalg.norm(goal-cur['hand'])>.4:raise Stop('waypoint')
  done,cur=send(goal,yaw,float(o),stage)
  if done:raise Stop('terminal')
  if not np.isfinite(cur['hand']).all():raise Stop('invalid hand')
  if stage.startswith('return'):
   if cur['opening']<.90:raise Stop('release aperture')
   if stage=='return-line':
    along=float(np.dot(cur['hand'][:2]-b,e))
    lateral=np.linalg.norm(cur['hand'][:2]-b-along*e)
    if lateral>.012 or abs(along)>sweep+.012 or abs(z-cur['hand'][2])>.014:raise Stop('return tracking')
  if stage in ('probe','carry','near','settle','press','transition','decompress') and not .35<=cur['opening']<=.935:raise Stop('unstable grasp')
  return goal-cur['hand']
 def align(xy,z,o,stage,tol=.004,least=2,limit=52):
  missed=0
  start=cur['hand'].copy();span=np.r_[xy,z]-start
  n=max(1,int(np.ceil(np.linalg.norm(span)/.13)))
  for j in range(1,n+1):
   pt=start+span*j/n;pt[2]=min(pt[2],table+.260)
   for step in range(limit):
    before=cur['hand'][2]
    delta=issue(pt[:2],pt[2],o,stage)
    if stage=='withdraw':
     if cur['opening']<.90:raise Stop('release aperture')
     if delta[2]>.012 and cur['hand'][2]<=before:missed+=1
     else:missed=0
     if missed>=2:raise NoProgress()
    if np.linalg.norm(delta)<tol and step+1>=least:break
   else:raise Stop(stage+' residual mm '+str(round(float(1e3*np.linalg.norm(delta)),2)))
 try:
  align(a,travel,1,'approach',.007)
  align(a,pickup+.045,1,'align')
  align(a,pickup,1,'lower',.003)
  align(a,pickup,0,'pinch',.003,14)
  off=float(cur['hand'][2]-table)
  if not .009<=off<=.020:raise Stop('pinch datum')
  log['offset']=off
  align(a,pickup+.043,0,'probe',.005,6)
  align(a,travel,0,'carry',.005)
  # Always approach from nearer end of the support. Abort before touching down on grip loss.
  p=b+sweep*e
  align(p,travel,0,'carry',.006)
  align(p,board+off+.038,0,'near')
  align(p,board+off+.008,0,'near',.003)
  bottom=board+off
  z=bottom-.0025
  cues=[]
  for _ in range(12):
   error=issue(p,z,0,'settle');cues.append(-float(error[2]))
   if np.linalg.norm(error[:2])>.015 or abs(error[2])>.018:raise Stop('touch residual')
  light=bool(np.median(cues[-3:])<.001)
  log['initial_error_mm']=1000*float(np.median(cues[-3:]))
  def compress(at,force):
   if not light:return
   if np.median(force[-3:])>=.001:return
   aperture=cur['opening']
   target=bottom-.0025
   for _ in range(3):
    if target<=board+.0065:break
    target=max(target-.001,board+.0065)
    for j in range(4):
     err=issue(at,target,0,'probe-pressure')
     force.append(-float(err[2]))
     if (not .35<=cur['opening']<=.935 or abs(aperture-cur['opening'])>.06 or
         np.linalg.norm(err[:2])>.013 or abs(err[2])>.015 or cur['hand'][2]<board+.005):raise Stop('pressure tracking')
    if np.median(force[-3:])>=.001:break
  compress(p,cues)
  # Relieve lateral drag during short transfers, then brake and re-seat
  # using the measured terminal hand position before each compression.
  anchors=1+int(np.floor(2*sweep/.026))
  log['anchors']=anchors
  for step in range(1,anchors):
   xy=b+e*(sweep-2*sweep*step/(anchors-1))
   q=cur['hand'][:2].copy()
   align(q,bottom+.006,0,'decompress',.003,4,18)
   align(xy,bottom+.006,0,'transition',.003,5,24)
   force=[]
   for n in range(13):
    err=issue(xy,bottom-.0025,0,'press');force.append(-float(err[2]))
    if np.linalg.norm(err[:2])>.013 or abs(err[2])>.015 or cur['hand'][2]<board+.005:raise Stop('press tracking')
   compress(xy,force)
  log['travel_mm']=float(1000*(sweep+np.dot(b-cur['hand'][:2],e)))
  xy=cur['hand'][:2].copy()
  align(xy,bottom+.002,0,'decompress',.004,4,18)
  align(xy,bottom+.002,1,'open',.005,18,30)
  if cur['opening']<.90:raise Stop('release aperture')
  # Prefer a low return along the measured corridor if it points
  # toward the base. Off-axis lateral returns would leave this corridor.
  radial=np.asarray(cur['base'][:2])-xy
  proj=float(radial@e)
  cross=float(np.linalg.norm(radial-proj*e))
  if proj>2*sweep and cross<=2*sweep:
   if np.linalg.norm(xy-(b-e*sweep))>.012:raise Stop('release drift')
   path=free_return(primary,plan)
   log['extraction']=path
   if not path['route']:raise Stop('return clearance')
   align(xy,board+.120,1,'return-up',.004,2,35)
   align(b+sweep*e,board+.120,1,'return-line',.004,2,35)
  else:
   try:align(xy,board+.188,1,'withdraw',.006)
   except NoProgress:
    if cur['hand'][2]<board+.120 or np.linalg.norm(cur['hand'][:2]-(b-e*sweep))>.012:raise Stop('blocked exit')
    path=free_return(primary,plan)
    log['second_exit']=path
    if not path['route']:raise Stop('blocked exit')
    align(xy,board+.120,1,'return-down',.004,2,35)
    align(b+sweep*e,board+.120,1,'return-line',.004,2,35)
  return dict(reason='complete',plan=plan,events=log)
 except Stop as exc:return dict(reason=str(exc),plan=plan,events=log)
