"""One-sided conservative veto using nominal hand hulls and visible RGB-D only.
No unseen state and no exit from an existing refusal. Units in metres except *_mm fields."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import ConvexHull
from airdive.planner import PlanningError

def vertices():
    data=json.loads(Path(__file__).with_name('nominal445.json').read_bytes())
    x,y,z=np.array(data['hand']['vertices']).T
    hand=np.c_[-y,x,z-.097]
    x,y,z=np.array(data['finger']['vertices']).T
    finger=np.c_[-y-.001,x,z-.0446]
    pad=np.array([[a,b,c] for a in (-.008,0) for b in (-.008,.008) for c in (-.0116,.0044)])
    finger=np.vstack([finger,pad])
    return hand,finger+[-.04,0.,0.],finger*[-1.,-1.,1.]+[.04,0.,0.]

def intersection(cloud,verts,height):
    raised=verts+[0.,0.,height]
    hull=np.vstack([verts,raised])
    plane=ConvexHull(hull).equations
    assert np.max(abs(np.linalg.norm(plane[:,:3],axis=1)-1))<1.e-6
    # Keep every point inside or within a 25 mm expanded AABB.
    local=cloud[np.all((cloud>=hull.min(0)-.025)&(cloud<=hull.max(0)+.025),axis=1)]
    if len(local)==0:return dict(points=0,inside=0)
    sd=np.max(local@plane[:,:3].T+plane[:,3],axis=1)
    result=dict(points=len(local),inside=int((sd<0).sum()),min_plane_mm=1000*float(sd.min()),witness=local[sd.argmin()].tolist())
    # Contact-onset height for downward travel with constant rotation.
    eq=ConvexHull(verts).equations;dist=local@eq[:,:3].T+eq[:,3]
    down=eq[:,2]<-1.e-8;up=eq[:,2]>1.e-8;side=~(up|down)
    high=(dist[:,down]/eq[down,2]).min(1);low=(dist[:,up]/eq[up,2]).max(1)
    valid=(high>low)&(high>0)&(low<height)
    if side.any():valid&=(dist[:,side]<=0).all(1)
    result['first_overlap_above_goal_mm']=float(1000*high[valid].max()) if valid.any()else None
    return result

def screen(pts,valid,src,safe_height,yaw):
    travel=safe_height-src[2]
    if not np.isfinite(travel) or travel<=0:raise PlanningError('invalid descent')
    cloud=pts[valid]
    c,s=np.cos(yaw),np.sin(yaw)
    orientation=np.array([[-s,c,0.],[c,s,0.],[0.,0.,-1.]])
    result=[]
    for sign in (1,-1):
        rot=orientation*np.array([sign,sign,1.])
        parts={name:intersection(cloud,v@rot.T+src,travel) for name,v in zip(('palm','left_open','right_open'),vertices())}
        result.append(dict(sign=sign,parts=parts))
    return result

def guard(pts,valid,src,safe_height,yaw,detail):
    checks=screen(pts,valid,src,safe_height,yaw)
    detail['descent_hulls']=checks
    if any(test['inside']for row in checks for test in row['parts'].values()):
        raise PlanningError('nominal hand descent intersects observed depth')
