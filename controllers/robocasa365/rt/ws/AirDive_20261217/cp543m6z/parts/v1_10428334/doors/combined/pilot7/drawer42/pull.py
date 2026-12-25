"""Native RGB-D + base/hand pose only. A side hint is not a grasp until a second view confirms it."""
import re
from scipy.spatial.transform import Rotation as R
from numpy.linalg import norm
from .depth import *
from . import roll,mesh
class Stop(Exception):pass
def yes(x,msg):
    if not x:raise Stop(msg)
def pose(d):return (R.from_quat(d['rot'])*R.from_euler('z',-np.pi/2)).as_matrix()
Q=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
def grasp_axes(p):
    sign=np.copysign(1.,p[1])
    return R.from_rotvec([0.,0.,-.262*sign]).as_matrix()@Q@np.diag([sign,sign,1.])
def language(text):
    m=re.fullmatch(r'open the (left|right|middle|center) drawer',' '.join(text.lower().strip(' .').split()))
    yes(m,'unsupported drawer request')
    return dict(left=1,right=-1,middle=0,center=0)[m.group(1)]
def candidates(f,log,estimate=None):
    yes(f['depth'].shape==(256,256)and f['rgb'].shape==(256,256,3),'unexpected observation')
    pts=cloud(f).reshape(-1,3);yes(np.isfinite(pts).all(),'invalid geometry')
    x,y,z=pts.T
    m=(abs(y)<.69)&(z>.590)&(z<.77)&(x>.07)&(x<.70)
    if estimate is not None:m&=abs(x-estimate)<.019
    n,e=np.histogram(x[m],np.arange(.06,.72,.002))
    peak=e[np.argmax(n)]+.001;wall=m&(abs(x-peak)<.003)
    log.update(support=int(wall.sum()))
    yes(wall.sum()>160 and np.ptp(y[wall])>.28,'no support')
    face=float(np.median(x[wall]));log['face']=face
    slope=np.linalg.lstsq(np.c_[y[wall],z[wall],np.ones(wall.sum())],x[wall],rcond=None)[0][:2]
    log['slope']=slope;yes(norm(slope)<.029,'oblique face')
    # The horizontal worktop delimits the upper panel row. Only a distinct band is accepted.
    surf=(x>face-.047)&(x<face+.37)&(abs(y)<.56)&(z>.86)&(z<1.02)
    n,e=np.histogram(z[surf],np.arange(.86,1.02,.002))
    ok=surf&(abs(z-e[n.argmax()]-.001)<.0028)
    yes(ok.sum()>120 and np.ptp(y[ok])>.185,'no worktop')
    top=log['top']=float(np.median(z[ok]))
    a=pts[(abs(y)<.775)&(x<face-.008)&(x>face-.066)&(z>top-.19)&(z<top-.063)]
    a=a[np.argsort(a[:,1])]; bars=log['bars']=[]
    if not len(a):return bars
    for k in np.split(a,np.flatnonzero(np.diff(a[:,1])>.021)+1):
        if len(k)<9:continue
        lo,hi=k.min(0),k.max(0);span=hi-lo
        if not .019<span[1]<.197 or span[2]>.040:continue
        cy=(lo[1]+hi[1])*.5;ctr=k[abs(k[:,1]-cy)<span[1]*.268]
        if len(ctr)<4:continue
        anchor=np.array([np.quantile(ctr[:,0],.18),cy,(ctr[:,2].max()+ctr[:,2].min())*.5])
        relief=face-anchor[0];widths=np.ptp(ctr,axis=0)
        if not(.014<relief<.061 and widths[2]<.034 and widths[0]<.018):continue
        full=span[1]>=.079 and len(ctr)>=9 and widths[1]>=.031 and len(np.unique(np.floor(ctr[:,1]/.01)))>=4
        bars.append(dict(lo=lo,hi=hi,anchor=anchor,full=bool(full),n=len(k),middle=len(ctr),relief=relief,spread=widths))
    return bars
def choose(text,f,log):
    sign=language(text);log['side']=sign
    bars=candidates(f,log)
    opts=[k for k in bars if (sign*k['anchor'][1]>.040 if sign else abs(k['anchor'][1])<.075)]
    yes(len(opts)==1,'no unique drawer on requested side')
    a=opts[0];p=a['anchor'];yes(.205<p[0]<.421 and abs(p[1])<.59,'out of range')
    if not a['full']:
        yes(any(k['full']and norm((k['anchor']-p)[[0,2]])<.013 for k in bars),'unconfirmed fragment')
    return a
def clear(f,log):
    from . import roll
    h=hand(f);u=pose(f)
    yes(.20<h[0]<.284 and abs(h[1])<.047 and 1.20<h[2]<1.36 and u[2,2]<-.9,'invalid home')
    H,F=roll.tool()
    for part in [H,*[a+[np.sign(a[:,0].mean())*.04*min(.65,max(.40,f['opening'])),0.,0.]for a in np.split(F,2)]]:
        yes(np.min((part@u.T+h)[:,2])>1.14,'initial height')
    x,y,z=cloud(f).reshape(-1,3).T
    from .mesh import flange
    # Never discard an observed point from the previous guard.
    q=cloud(f).reshape(-1,3)
    rear=(x>-.20)&(x<=.02)&(abs(y)<.17)&(z>1.112)&(z<1.195)
    widths=[0.,.025,.04]
    pieces=[H,flange()]+[part+[np.sign(part[:,0].mean())*width,0.,0.] for part in np.split(F,2) for width in widths]
    low=min(np.min((part@u.T+h)[:,2])for part in pieces)
    if rear.any():
        gap=float(low-z[rear].max())
        log['rear_clearance']=gap
        yes(gap>.030,'blocked above rear')
    obstruction=(x>.02)&(x<h[0]+.13)&(abs(y)<.17)&(z>1.112)&(z<1.195)
    log.update(upper_blocked=int(obstruction.sum()))
    yes(not obstruction.any(),'high obstacle')
def propose(text,f,log):
    chosen=choose(text,f,log)
    clear(f,log)
    loc=chosen['anchor']
    # Do not treat a rear depth absence as clearance. Bounded incremental moves only.
    q=cloud(f).reshape(-1,3);x,y,z=q.T
    block=(x>-.24)&(x<.10)&(abs(y)<.145)&(z>.018)&(z<.673)
    log['rear_low']=int(block.sum());yes(not block.any(),'visible rear obstruction')
    dx=float(np.clip(loc[0]-.504,-.205,-.125))
    # Keep a wider stance for a low horizontal grip. When one edge is occluded,
    # stand a little nearer to the seen edge. Always locate the center optically later.
    span=.286 if chosen['full'] else .241
    dy=float(np.clip(loc[1]-np.copysign(span,loc[1]),-.334,.334))
    if abs(dy)<.036:dy=0.
    return chosen,dx,dy
def register(v,origin,a,first,d,required=True):
    ref=rotation(origin['quat']);T=rotation(v['quat']).T@ref
    shift=(v['base']-origin['base'])@ref
    candidates(v,d,first['face']-shift[0])
    err=abs(d['face']+shift[0]-first['face'])
    d.update(surface_error=err,shift=shift)
    yes(err<.007 and abs(d['top']-first['top'])<.010,'inconsistent support')
    ok=[]
    for k in d['bars']:
        z=k['reference']=k['anchor']@T+shift
        delta=k['difference']=z-a['anchor']
        if not k['full']or norm(delta[[0,2]])>.010:continue
        lo,hi=(np.array([k['lo'],k['hi']])@T+shift)[:,1]
        if a['full']and abs(delta[1])>.015:continue
        if min(hi,a['hi'][1])-max(lo,a['lo'][1])<.016:continue
        if not lo-.004<a['anchor'][1]<hi+.004:continue
        ok.append(k)
    if required:yes(len(ok)==1,'no matched full handle')
    return ok[0]if len(ok)==1 else None
def sweep(f,k,log):
    pts=cloud(f).reshape(-1,3);p=k['anchor'];face=log['face']
    yes(k['full']and .446<p[0]<.562 and abs(p[1])<.316 and norm(p[:2])<.604,'not in reach')
    width=k['spread'][2]
    yes(.004<width<.029 and k['relief']>.017,'unknown cross section')
    # The only permitted intentionally contacted points are within the bar's central raised patch.
    dx=min(.009,k['relief']-.015)
    t=p+[dx,0,0];log.update(grasp=t)
    bar=(abs(pts[:,1]-p[1])<.034)&(abs(pts[:,2]-p[2])<.019)&(pts[:,0]>p[0]-.005)&(pts[:,0]<min(p[0]+.016,face-.007))
    yes(bar.sum()>=9,'thin contact support')
    h=hand(f);u=pose(f)
    yes(.18<h[0]<.32 and abs(h[1])<.08 and 1.20<h[2]<1.39 and u[2,2]<-.9,'home')
    yes(.23<t[0]-.082<.48 and .752<t[2]<.856,'descent range')
    H,F=roll.tool()
    widths=[np.vstack([a+[np.sign(a[:,0].mean())*w,0.,0.]for w in (0.,.029)])for a in np.split(F,2)]
    pieces=[*widths,H,mesh.flange()]
    # Guard downstroke, approach and withdrawal up to the safe near-body standoff.
    scene=pts[~bar]-t; l=-min(.302,t[0]-.225)
    # Preserve full swept-hull checks. If that envelope is blocked, actually
    # change all three waypoints, then test the full envelope a second time.
    log['envelopes']=[]
    for route in ((-.082,-.082,-.033),(-.092,-.092,-.052)):
        gaps=[]
        for part in pieces:
            b=part@grasp_axes(t).T
            gaps.append([roll.separation(scene,np.vstack([b,b+[l,0.,0.]])),
                         roll.separation(pts-t,np.vstack([b+[route[0],0.,.325],b+[route[1],0.,.054],b+[route[2],0.,0.]]))])
        log['envelopes'].append(dict(route=route,gaps=np.asarray(gaps)*1e3))
        if np.min(gaps)>.0025:break
    log.update(clearance_mm=np.asarray(gaps)*1e3,pull=l,contact_count=int(bar.sum()),route=route)
    yes(np.min(gaps)>.0025,'approach blocked')
    approach=(pts[:,0]>t[0]-.223)&(pts[:,0]<t[0]-.06)&(abs(pts[:,1]-p[1])<.082)&(pts[:,2]>.72)&(pts[:,2]<1.205)
    yes(not approach.any(),'blocked vertical corridor')
    # Evaluate a *separate* extension to a near-body standoff. A denied
    # extension cannot change the already authorised normal stroke.
    ext=log['extension']={}
    reach=t[0]-.147
    left=-min(.37,reach)
    more=[roll.separation(scene,np.vstack([part@grasp_axes(t).T+[j,0.,0.]for j in (l,left)]))for part in pieces]
    rear=(pts[:,0]>.09)&(pts[:,0]<.237)&(abs(pts[:,1]-p[1])<.130)&(pts[:,2]>.535)&(pts[:,2]<1.038)
    ext.update(terminal=left,clearance_mm=1000*np.array(more),lane=int(rear.sum()))
    ext['eligible']=bool(.241<abs(t[1])<.312 and min(more)>.0025 and not rear.any() and left<l-.026)
    return t,l
