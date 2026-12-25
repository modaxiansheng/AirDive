import cv2,numpy as np
def fit(pts):
    assert pts.ndim==2 and pts.shape[1]==2
    if len(pts)<16 or not np.isfinite(pts).all():return
    pts=np.asarray(pts,dtype=float)
    origin=pts.mean(axis=0)
    z=pts-origin
    h=np.column_stack((2*z,np.ones(len(z))))
    v,_,rank,_=np.linalg.lstsq(h,(z*z).sum(axis=1),rcond=1e-5)
    if rank<3:return
    center=v[:2]+origin
    r=float(np.median(np.linalg.norm(pts-center,axis=1)))
    for _ in range(7):
        delta=center-pts
        radial=np.linalg.norm(delta,axis=1)
        residual=radial-r
        weights=np.sqrt(1/(1+np.square(residual/.003)))
        h=np.column_stack((delta/np.maximum(radial[:,None],1e-8),-np.ones(len(pts))))
        upd,_,rank,_=np.linalg.lstsq(h*weights[:,None],-residual*weights,rcond=1e-5)
        if rank<3:return
        center+=upd[:2];r+=upd[2]
    delta=pts-center
    err=np.abs(np.linalg.norm(delta,axis=1)-r)
    theta=np.sort(np.arctan2(delta[:,1],delta[:,0]))
    arc=360-np.rad2deg(np.max(np.diff(np.r_[theta,theta[0]+2*np.pi])))
    med,p90=np.quantile(err,[.5,.9])
    return dict(center=center.tolist(),r=float(r),arc=float(arc),med=float(med),p90=float(p90))

def audit(p,tab):
    z=(p.points[:,2]-tab)/p.height
    band=(z>.18)&(z<.78)
    pts=p.points[:,:2]
    cap=pts[z>1-.003/p.height]
    wall=pts[band]
    shell=fit(wall)
    lower=fit(pts[band&(z<.48)])
    upper=fit(pts[band&(z>=.48)])
    info=dict(xy=p.xy.tolist(),height=float(p.height),box=list(map(float,p.box)),size=p.size.tolist(),
        edge=bool(np.min(p.box[:2])<=0 or np.max(p.box[2:])>=1000),count=len(wall),
        capcount=len(cap),shell=shell,lower=lower,upper=upper)
    missing=[n for n,v in [('side wall',shell),('lower',lower),('upper',upper),('cap',len(cap)>=3)]if not v]
    if missing:return dict(info,rejected=missing)
    cc,rc=cv2.minEnclosingCircle(np.ascontiguousarray(cap,np.float32))
    # cv2's implementation adds a 0.1 mm margin. Retain this conservatively.
    r=shell['r'];xy=np.asarray(shell['center'])
    half=np.linalg.norm(np.subtract(upper['center'],lower['center']))
    dis=np.linalg.norm(np.subtract(xy,cc));dr=abs(r-rc)
    reach=np.quantile(np.linalg.norm(cap-xy,axis=1),.95)
    failures=[k for k,v in {
       'samples':len(wall)>=60, 'support_arc':shell['arc']>=90,
       'median':shell['med']<=.0025, 'p90':shell['p90']<=.005,
       'radius':.024<=r<=.044, 'center_agreement':dis<=.007, 'radius_agreement':dr<=.007,
       'top_extent':reach<=r+.004, 'split_wall':half<=.006}.items() if not v]
    info.update(cap_center=list(cc),cap_radius=rc,split_d=float(half),top_d=float(dis),width_d=float(dr),
       top_extent=float(reach),xy_difference=float(np.linalg.norm(xy-p.xy)),rejected=failures)
    return info

