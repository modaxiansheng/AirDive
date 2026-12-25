"""What the depth image shows: bodies split at depth steps, and one search for a gripper attitude that serves a whole motion.
Used by canpot.py, basket6.py and shoes6.py. Inputs: RGB-D, calibration, hand state, public robot files. Metres and radians."""
from dataclasses import dataclass
import numpy as np
import cv2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import contact5 as c
from reach.kin import attitude

def bodies(cloud,use,gap=.012,least=60):
    """Pixels that are neighbours in the image and in space. Two things that only overlap in the picture are two bodies."""
    H,W=use.shape;idx=np.arange(H*W).reshape(H,W);a,b=[],[];s=slice
    for p,q in(((s(None),s(None,-1)),(s(None),s(1,None))),((s(None,-1),s(None)),(s(1,None),s(None)))):
        ok=use[p]&use[q]&(np.linalg.norm(cloud[p]-cloud[q],axis=-1)<gap);a.append(idx[p][ok]);b.append(idx[q][ok])
    a,b=np.concatenate(a),np.concatenate(b);lab=connected_components(coo_matrix((np.ones(len(a)),(a,b)),(H*W,H*W)),False)[1].reshape(H,W)
    v,n=np.unique(lab[use],return_counts=True);return[use&(lab==k)for k,m in zip(v,n)if m>=least]

@dataclass
class Body:
    mask:np.ndarray
    points:np.ndarray
    xy:np.ndarray
    size:np.ndarray      # short, long side of the seen outline
    yaw:float            # direction of the long side
    height:float
    box:tuple            # 0..1000, as the model boxes
    colour:np.ndarray    # median HSV
    edge:bool
def scene(obs,low=.004,high=.24):
    cloud,good=c.cloud(obs);z=cloud[...,2]-obs.table_z;own=c.own_hands(obs,cloud);H,W=good.shape;hsv=cv2.cvtColor(obs.camera.rgb,cv2.COLOR_RGB2HSV);out=[]
    for m in bodies(cloud,good&(z>low)&(z<high)&~own):
        p=cloud[m];xy,wh,a=cv2.minAreaRect(p[:,:2].astype('f'));v,u=np.nonzero(m)
        out.append(Body(m,p,np.array(xy),np.sort(wh),float(np.deg2rad(a)+(np.pi/2 if wh[0]<wh[1]else 0)),float(np.quantile(p[:,2],.99)-obs.table_z),
            tuple(np.array([u.min(),v.min(),u.max()+1,v.max()+1])*1000/[W,H,W,H]),np.median(hsv[m],0),bool(u.min()<2 or v.min()<2 or u.max()>W-3 or v.max()>H-3)))
    return cloud,good&~own,out

def attitudes(yaws,leans=(0.,.27,.54),ring=8):
    """(yaw, lean, azimuth), the least inclined first."""
    return[(y,l,a)for l in leans for y in yaws for a in((0.,)if not l else np.arange(ring)*2*np.pi/ring)]
def tree(points,near,radius=.35):
    p=points[np.linalg.norm(points[:,:2]-np.asarray(near)[:2],axis=1)<radius];return cKDTree(p)if len(p)else None
def serve(hand,table_z,options,ways,start,checks=(),limit=None):
    """First option (given in order of preference) with one smooth arm motion through every waypoint.
    ways: function option -> list of (phase, xyz, rot). checks: functions (option, ways) -> metres of room, must be >0.
    Key poses of all options are solved in one batch, only survivors get the dense path with the 0.10 m steps of the adapter."""
    todo=[]
    for o in options:
        w=ways(o)
        if w is not None:todo.append((o,w))
    if not todo:return None
    n=[len(w)for _,w in todo];q,good=c.solve(hand,[x for _,w in todo for _,x,_ in w],[r for _,w in todo for _,_,r in w],table_z)
    k=0;tried=0
    for(o,w),m in zip(todo,n):
        ok=good[k:k+m].any(1).all();k+=m
        if not ok or any(f(o,w)<=0 for f in checks):continue
        P,R=[],[];a,b=start
        for _,x,r in w:u,v=c.line(a,b,x,r);P.append(u);R.append(v);a,b=x,r
        Q,G=c.solve(hand,np.concatenate(P),np.concatenate(R),table_z,free=.012)
        if c.path(Q,G)is not None:return o,w
        tried+=1
        if limit and tried>=limit:return None
    return None
