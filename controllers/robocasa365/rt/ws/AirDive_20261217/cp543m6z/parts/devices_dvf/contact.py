"""Fit an observed hinge and validate the raised edge against two depth strips."""
import numpy as np
from depth import cloud,hand
def estimate(v,w,r):
    d=r['repeat'];center=float(np.mean(d['y']));x,y,z=cloud(v).transpose(2,0,1)
    # The depth slope at the far end constrains the unseen hinge.
    h=d['body'];rear=(x>h-.054)&(x<h-.014)&(abs(y-center)<.104)&(z>d['table']+.011)&(z<d['bar_z']+.008)
    if rear.sum()<46 or np.ptp(x[rear])<.030:return
    slope,c=np.polyfit(x[rear],z[rear],1)
    # Single pixels at the glass edge belong to something else. Fit the main line, then ask for most of the points on it.
    X,Z=x[rear],z[rear];i,j=np.where(X[:,None]-X[None]>.012);slope=float(np.median((Z[i]-Z[j])/(X[i]-X[j])));c=float(np.median(Z-slope*X))
    for tol in(.004,.0025):
        ok=abs(slope*X+c-Z)<tol
        if ok.sum()<max(30,.6*len(X)):return
        slope,c=np.polyfit(X[ok],Z[ok],1)
    if not -.33<slope<-.08:return
    x0=h-.006;z0=slope*x0+c
    if not .010<z0-d['table']<.061:return
    # Estimate the inclination away from the wrist. Use the visible far
    # depth and the leading edge as two independent consistency tests.
    history=r['profile']=[]
    delta=-np.sign(r['slot'][1]-center)*.073
    for a in [v,w]:
        p=cloud(a);x,y,z=p.transpose(2,0,1)
        if not np.isfinite(p).all():return
        mask=(z>z0-.015)&(z<z0+.175)&(abs(y-center-delta)<.068)
        first=mask&(x>d['front']-.010)&(x<d['front']+.091)
        far=mask&(x>h-.055)&(x<h-.039)
        if first.sum()<30 or far.sum()<5:return
        inc=np.arctan2(z-z0,x0-x)
        rad=float(np.quantile(inc[first],.90));support=float(np.quantile(inc[far],.75))
        history.append(dict(front=rad,back=support,n=int(first.sum()),support_n=int(far.sum())))
        if abs(support-rad)>.09 or np.ptp(y[first&(abs(inc-rad)<.023)])<.051:return
    init=history[0]['front']
    if abs(init+np.arctan(slope))>.06 or not .27<rad-init<.50:return
    wrist=hand(w)
    radius=np.hypot(wrist[0]-x0,wrist[2]-z0)
    theta=np.arctan2(wrist[2]-z0,x0-wrist[0])
    if not .190<radius<.292 or not .004<rad-theta<.115:return
    r['inferred_hinge']=np.r_[x0,z0]
    return x0,z0,theta,radius,rad-theta
