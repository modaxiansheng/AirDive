"""Estimate free end of a tilting head by its visible bowl rim. No scene identifiers."""
from depth import cloud
import numpy as np
import roll
def path(f,r):
    pc=cloud(f).reshape(-1,3)
    x,y,z=pc.T
    h=z-r['surface']
    region=(x>.33)&(x<.564)&(abs(y)<.24)
    hi=region&(h>.241)&(h<.37)
    lo=region&(h>.123)&(h<.195)
    r.update(head_points=int(hi.sum()),rim_points=int(lo.sum()))
    if hi.sum()<280 or lo.sum()<120:return None
    rim=lo&(x<np.quantile(x[lo],.01)+.023)
    if rim.sum()<30:return None
    bowl=float(np.median(y[rim]));mid=float(np.median(y[hi]))
    d=float(np.sign(bowl-mid));outer,inner=np.quantile(y[hi]*d,[.992,.008])
    width=outer-inner
    r.update(rim_y=bowl,mid=mid,direction=d,tip=outer,rear=inner,span=width)
    # The upright can extend beyond the central crop. Measure only the
    # continuous upper housing next to the censored back edge.
    if inner<-.228:
        ext=(x>.33)&(x<.564)&(h>.241)&(h<.37)&(abs(y)<.34)
        yy=d*y[ext]; back=float(np.quantile(yy,.008))
        fringe=np.sort(yy[(yy<=inner+.008)&(yy>=back)])
        if len(fringe)>=12 and np.max(np.diff(fringe))<.004 and .004<inner-back<.026:
            r.update(extended_span=outer-back,rear_visible=len(fringe))
    if not .035<abs(mid-bowl)<.146 or not .21<width<.36:return None
    face=hi&(y*d>outer-.051)
    if face.sum()<25:return None
    fx=float(np.median(x[face]))
    piston=(x>.14)&(x<.319)&(abs(y)<.396)&(h>.091)&(h<.437)
    r['raw_obstacle']=int(piston.sum())
    if piston.any() and f['opening']*.08<.002:
        # Subtract a point only inside the calibrated hull of a single
        # closed finger. Never bridge the space between the fingers.
        from scipy.spatial import ConvexHull
        from scipy.spatial.transform import Rotation as R
        from depth import hand
        hand_R=(R.from_quat(f['rot'])*R.from_euler('z',-np.pi/2)).as_matrix()
        local=(pc[piston]-hand(f))@hand_R
        finger=roll.tool()[1]
        assert len(finger)%2==0
        self_hit=np.zeros(len(local),dtype=bool)
        for part in np.split(finger,2):
            mat=ConvexHull(part).equations
            self_hit|=(local@mat[:,:3].T+mat[:,3]).max(axis=1)<-.0005
        piston[piston]=~self_hit
        r['inside_finger']=int(self_hit.sum())
    r.update(face=fx,obstacle=int(piston.sum()))
    if not .385<fx<.544 or piston.any():return None
    # Choose a supported, narrow approach before committing the arm. Evaluate
    # the entire convex swept volumes, including the asymmetric housing.
    palm,fingers=roll.tool();palm=np.vstack([palm,palm*[-1,-1,1]])
    pc=pc[(x>.16)&(x<.79)&(abs(y)<.52)&(h>.062)&(h<.473)]
    viable=[]
    # The arm is mounted on the right. A tangent entry from the right
    # keeps the elbow outside the fixture (positive y would cross the base).
    square=d<0 and fx<.51
    for yaw in ([90.,82.]if square else [])+[36.,53.,67.]:
        a=-d*np.radians(yaw);axis=np.r_[np.cos(a),np.sin(a),0.]
        pitch=np.radians(73.)
        R=roll.pose(axis,pitch,0.)
        shape=[v@R.T for v in (palm,fingers)]
        for bite in ([.033] if yaw>=82 else [.016]):
            for front in ([fx+.022,fx+.016,fx] if yaw>=82 else [fx+.016,fx,fx-.010]):
                for gap in ([.219,.222,.225] if yaw>=82 else [.218,.210,.226,.202]):
                    pos=np.r_[front,d*(outer-bite),r['surface']+gap]
                    stand=pos-.112*axis
                    if abs(stand[1])>.343:continue
                    corner=np.r_[.254,stand[1],stand[2]+.055]
                    tight=float('inf')
                    for m in shape:
                        # Two straight segments, already aligned at the bend.
                        for p,q in ((corner,stand),(stand,pos)):
                            tight=min(tight,roll.separation(pc,np.vstack([m+p,m+q])))
                            if tight<.008:break
                        if tight<.008:break
                    if tight>=.008:
                        score=min(tight,.014)+.52*bite+.3*(front-fx)-.00008*yaw-.27*abs(gap-.218)
                        viable.append(dict(bite=bite,yaw=yaw,pitch=pitch,axis=axis,clearance=tight,score=score,
                            approach=stand,corner=corner,point=pos))
    r.update(feasible=len(viable))
    if not viable:return None
    result=max(viable,key=lambda b:b['score'])
    r['plan']=result
    return result
