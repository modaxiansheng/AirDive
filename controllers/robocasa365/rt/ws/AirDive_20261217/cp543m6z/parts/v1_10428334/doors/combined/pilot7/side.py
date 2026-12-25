"""Infer an upright free edge from a side surface when its front strip is hidden."""
import numpy as np
def side_profile(p,side):
    x,y,z=p.reshape(-1,3).T
    u=y*side
    # Reject the robot and shelf interiors. Look for persistent vertical
    # planes, with one near-frontal closed leaf opposite the side plane.
    front=(u<-.205)&(u>-.52)&(z>1.03)&(z<1.56)&(x>.46)&(x<.805)
    if np.count_nonzero(front)<240:return None
    face=float(np.median(x[front]))
    if np.count_nonzero(front&(abs(x-face)<.028))<.50*np.count_nonzero(front):return None
    mask=(x>.145)&(x<face+.055)&(u>.15)&(u<.55)&(z>1.025)&(z<1.70)
    if mask.sum()<280:return None
    x,u,z=x[mask],u[mask],z[mask]
    # Pick a line supported by at least four distinct vertical strips
    # across 14 cm of the same planar surface. Refine using inliers only.
    span=np.arange(.15,.80,.012)
    best=None
    for slope in np.linspace(-.4,.4,33):
        intercept=u-slope*(x-face)
        counts=np.histogram(intercept,bins=span)[0]
        a=int(np.argmax(counts))
        if best is None or int(counts[a])>best[0]:best=(int(counts[a]),slope,float((span[a]+span[a+1])/2))
    n,s,h=best
    if n<160:return None
    sel=abs(u-s*(x-face)-h)<.011
    if np.ptp(x[sel])<.14 or np.ptp(z[sel])<.25:return None
    if np.count_nonzero(np.histogram(x[sel],bins=np.arange(.12,.86,.04))[0]>=10)<4:return None
    s,h=np.polyfit(x[sel]-face,u[sel],1)
    if not -.42<s<.42 or not .20<h<.565:return None
    xx=x[sel];zz=z[sel]
    low=float(np.percentile(xx,2))
    if np.percentile(xx,95)<face-.13:return None
    # The open face is approximately one half-appliance wide. Use the
    # nearer of the visible side end and a width estimated from the facade.
    seam=side_profile_seam(p,side,face)
    radius=float(np.clip(h-seam,.33,.50))
    x0=float(np.clip(min(low,face+.047-radius/np.hypot(1,s)),.145,.355))
    y0=float(h+s*(x0-face))
    if not .13<y0<.51:return None
    block=(x<x0+.135)&(abs(u-y0)<.16)
    outer=max(y0+.08,float(np.percentile(u[block],99))) if block.any()else y0+.08
    return dict(x=x0,y=min(.47,y0+.027),side=side,outer=min(.53,outer),pixels=int(sel.sum()),
                height=float(np.ptp(zz)),extent=float(np.ptp(xx)),frame_x=face,line=[float(s),float(h)],seam=seam,
                side_estimate=True)
def side_profile_seam(p,side,face):
    x,y,z=p.reshape(-1,3).T
    u=side*y
    sel=(abs(x-face)<.023)&(u<.18)&(u>-.5)&(z>1.05)&(z<1.61)
    return float(np.clip(np.percentile(u[sel],97) if sel.any()else 0.,-.17,.08))
