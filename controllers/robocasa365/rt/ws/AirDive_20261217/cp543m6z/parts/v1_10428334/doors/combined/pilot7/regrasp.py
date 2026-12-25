"""Infer a symmetric regrasp only from original and released primary observations."""
from dial import *
def locate(f,g,after,t,a,goal,report):
    import roll
    from mesh import flange
    world=t@rotation(f['quat']).T+np.r_[f['base'][:2],0]
    def anchor(v):return (world-np.r_[v['base'][:2],0])@rotation(v['quat'])
    yes(norm(g['base']-after['base'])<.008,'base drift')
    tar=anchor(after);pc=cloud(after).reshape(-1,3)
    off=pc-tar
    hit=(off[:,0]>-.007)&(off[:,0]<.008)&(norm(off[:,1:],axis=1)<.024)
    report['count']=int(hit.sum())
    yes(hit.sum()>=6,'ridge occluded')
    q=off[hit];ang,ratio=axis(q)
    center=(q.min(0)+q.max(0))*.5
    delta=(ang-a+np.pi/2)%np.pi-np.pi/2
    b=a+delta
    report.update(rotated_deg=np.rad2deg(b),ratio=ratio,shift=center,observed_incr_deg=np.rad2deg(delta))
    yes(ratio>=1.7 and norm(center)<.009,'inconsistent ridge')
    yes(np.sign(goal-a)*delta>.1 and abs(goal-b)<.28,'no verified partial rotation')
    yes(norm(hand(after)-tar+[.084,0,0])<.007 and abs(after['opening']-.31)<.113,'standoff hold')
    c=cloud(g).reshape(-1,3)-anchor(g)
    # The entire roll sweep fits inside a cylinder on the approach axis.
    # Check the pre-motion view so the current arm cannot hide the target.
    H,F=roll.tool();J=flange()
    pieces=[np.vstack([v,v+[.017*np.sign(v[:,0].mean()),0.,0.]])for v in np.split(F,2)]
    obstacles=[]
    for v in [*pieces,H,J]:
        blocked=(c[:,0]>-.084+v[:,2].min()-.012)&(c[:,0]<-.084+v[:,2].max()+.012)&(norm(c[:,1:],axis=1)<norm(v[:,:2],axis=1).max()+.012)
        obstacles.append(int(blocked.sum()))
    report['standoff_obstacles']=obstacles
    yes(not any(obstacles),'rotation envelope')
    # Original contact corridor and geometry thresholds. Keep the fascia.
    target=(norm(c[:,1:],axis=1)<.0245)&(c[:,0]<.019)&(c[:,0]>-.011)
    points=c[~target]
    near=points[(points[:,0]>-.387)&(points[:,0]<.031)&(abs(points[:,1])<.235)&(abs(points[:,2])<.218)]
    sign=np.sign(goal-a)
    begin=b-sign*np.pi;end=sign*np.pi/2-sign*np.pi
    gaps=[]
    for angle in np.linspace(begin,end,12):
        Q=orientation(angle)
        for part in [*pieces,H,J]:
            shape=part@Q.T
            gaps.append(roll.separation(near,np.vstack((shape,shape+[-.084,0.,0.]))))
    report['min_mm']=float(1000*min(gaps));yes(min(gaps)>.0025,'blocked second approach')
    return float(begin),float(end)
