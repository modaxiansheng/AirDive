"""Enumerate additional physical side-grasp headings without changing any clearance test."""
from tray import require,mm,mesh,gap,perceive,v3,cKDTree,Rotation,np,PlanningError
def _route(obs,src,box,log,extra):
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
 for delta in ([.028,.024] if extra else [.020,.016,.012,.008]):
  if extra and delta>.75*rad:continue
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
  for dtheta,degrees in [(ang,k)for k in [8,12,16,20,25,30,36,40,42,44,46,48] for ang in [0,15,-15,30,-30]]:
   w=np.deg2rad(dtheta);u2=np.cos(w)*u+np.sin(w)*s;s2=np.cos(w)*s-np.sin(w)*u
   pitch=np.deg2rad(degrees)
   rot=Rotation.from_rotvec(-pitch*v3(s2,0.)).as_matrix()@np.column_stack((v3(s2,0.),v3(u2,0.),[0,0,-1.]))
   for sign in [1,-1]:
    p=sign*(rad-.002)*s2
    h=top-.003
    pinch=v3(center+p,h)
    coords=np.array([pinch+[0,0,.117],pinch,pinch+[0,0,transit],v3(entry+p,h+transit),v3(place+p,h+transit),v3(place+p,h+mid[2]+.005),v3(place+p,h+mid[2]+.021),v3(entry+p,h+mid[2]+.026)])
    record=dict(degrees=degrees,side=sign,azimuth_deg=dtheta)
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
    carry=min(gap(site,hull(np.vstack([f,f+vec*.04*v3(s2,0)]),coords[1:])) for f,vec in zip(fingers,[1,-1]))
    record['finger_mm']=mm([fg,carry])
    if min(fg,carry)<.005:continue
    # After opening, check the same finger path against an upright translated mug.
    moved=pc[cup]+v3(place-center,mid[2])
    out=min(gap(moved,hull(f,coords[j:j+2])) for f in fingers for j in (5,6))
    record['exit_mm']=mm(out)
    if out<.005:continue
    log['selected']=dict(**record,offset_mm=mm(delta),positions=coords.tolist())
    return coords+[0,0,obs.table_z],np.arctan2(u2[1],u2[0]),pitch,v3(s2,0.)
 raise PlanningError('No tray route with measured clearance')


def plan(obs,src,box,log):
 # Only change an insertion point when this lowers the angular demand.
 original={};expanded={}
 try:
  base=_route(obs,src,box,original,False)
 except PlanningError as e:
  if str(e)!='No tray route with measured clearance':
   log.update(original)
   raise
  base=None
 if base is not None and original['selected']['degrees']<=30:
  log.update(original)
  return base
 try:
  next_route=_route(obs,src,box,expanded,True)
 except PlanningError as e:
  if str(e)!='No tray route with measured clearance':raise
  next_route=None
 if next_route is not None and (base is None or expanded['selected']['degrees']<original['selected']['degrees']):
  log.update(expanded)
  log['original_path']=original
  return next_route
 log.update(original)
 log['supplemental_path']=expanded
 if base is not None:return base
 raise PlanningError('No tray route with measured clearance')

def diagonal(obs,src,box,log):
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
 for delta in [.75*rad]:
  if delta>.75*rad:continue
  place=mid[:2]-u*delta
  d=R.query(disk+place)[0]
  report=dict(retreat_mm=mm(delta),support90=mm(np.quantile(d,.9)),support_max=mm(d.max()),poses=[])
  log['approaches'].append(report)
  if np.quantile(d,.90)>.010 or d.max()>.015:continue
  # The loaded cup translates at a fixed height until above its support.
  # Verify all observed points against a swept cylinder from the lip to the shelf.
  transit=mid[2]+.010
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
  for dtheta,degrees in [(ang,k)for k in [40,44,46,48,50,52,54,56] for ang in [0,15,-15,30,-30]]:
   w=np.deg2rad(dtheta);u2=np.cos(w)*u+np.sin(w)*s;s2=np.cos(w)*s-np.sin(w)*u
   pitch=np.deg2rad(degrees)
   rot=Rotation.from_rotvec(-pitch*v3(s2,0.)).as_matrix()@np.column_stack((v3(s2,0.),v3(u2,0.),[0,0,-1.]))
   for sign in [1,-1]:
    p=sign*(rad-.002)*s2
    h=top-.003
    pinch=v3(center+p,h)
    coords=np.array([pinch+[0,0,.117],pinch,pinch+[0,0,transit],v3(entry+p,h+transit),v3(place+p,h+transit),v3(place+p,h+mid[2]+.005),v3(place+p-u*.25*rad,h+mid[2]+.021),v3(entry+p,h+mid[2]+.026)])
    record=dict(degrees=degrees,side=sign,azimuth_deg=dtheta)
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
    carry=min(gap(site,hull(np.vstack([f,f+vec*.04*v3(s2,0)]),coords[1:])) for f,vec in zip(fingers,[1,-1]))
    record['finger_mm']=mm([fg,carry])
    if min(fg,carry)<.005:continue
    # After opening, check the same finger path against an upright translated mug.
    moved=pc[cup]+v3(place-center,mid[2])
    out=min(gap(moved,hull(f,coords[j:j+2])) for f in fingers for j in (5,6))
    record['exit_mm']=mm(out)
    if out<.005:continue
    log['selected']=dict(**record,offset_mm=mm(delta),positions=coords.tolist())
    return coords+[0,0,obs.table_z],np.arctan2(u2[1],u2[0]),pitch,v3(s2,0.)
 raise PlanningError('No tray route with measured clearance')


