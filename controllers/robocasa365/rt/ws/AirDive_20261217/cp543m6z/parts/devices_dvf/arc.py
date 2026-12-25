"""Infer a panel's pivot from a second depth observation, follow it under load."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from depth import cloud,hand,rotation
import roll
def plain(h,side,panel,report):
    c=cloud(panel).reshape(-1,3)
    p=report['plane']
    x,y,z=c.T
    u=(y-h['y'])*side
    mask=(u>.071)&(u<.410)&(z>1.393)&(z<1.481)&(x>p-.156)&(x<p+.027)
    if mask.sum()<120:
        # Use the strip below the measured rail contact, not the handle or upper wall.
        top=min(1.53,h['z']-.06)
        if top<=1.481:return None
        mask=(u>.071)&(u<.410)&(z>1.393)&(z<top)&(x>p-.156)&(x<p+.027)
    if mask.sum()<120 or np.ptp(y[mask])<.2:return None
    k,b=np.polyfit(u[mask],x[mask],1)
    if not .17<k<.437:return None
    valid=mask&(abs(x-(k*u+b))<.003)
    if valid.sum()<.85*mask.sum() or np.ptp(u[valid])<.2:return None
    k,b=np.polyfit(u[valid],x[valid],1)
    if not .17<k<.437:return None
    radius=float((p-b)/k)
    if not .32<radius<.527:return None
    angle=float(np.arctan(k))
    return dict(radius=radius,angle=angle,pixels=int(valid.sum()),residual=float(np.std(x[valid]-(k*u[valid]+b))))
def slab(x,u,z,plane,bounds,lower=False,upper=False):
    """Require the same pivot in two rows of the moving face.

    A recessed trim or an occluded lower edge can bias a single line fit.
    Fit the dominant depth in lateral bins before calculating the residual.
    """
    selection=(u>.071)&(u<.410)&(x>plane-.226)&(x<plane+.028)
    evidence=[]
    bands=((1.405,1.462),(1.625,1.745)) if lower else ((1.505,1.61),(1.625,1.745))
    if upper:bands=((1.562,1.635),(1.643,1.728))
    for low,high in bands:
        keep=selection&(z>low)&(z<high)
        if keep.sum()<180:return
        xx=x[keep];uu=u[keep]
        pts=[]
        for left in np.arange(.071,.401,.026):
            j=(uu>=left)&(uu<left+.026)
            if j.sum()>=13:pts.append((np.median(uu[j]),np.median(xx[j])))
        if len(pts)<8 or pts[-1][0]-pts[0][0]<.19:return
        pu,px=np.array(pts).T
        i,j=np.where(pu[:,None]-pu[None,:]>.065)
        k=np.median((px[i]-px[j])/(pu[i]-pu[j]))
        b=np.median(px-k*pu)
        for tol in (.004,.0016):
            ok=abs(xx-k*uu-b)<tol
            if ok.sum()<max(.74*len(xx),155) or np.ptp(uu[ok])<.185:return
            k,b=np.polyfit(uu[ok],xx[ok],1)
        if not bounds[0]<k<bounds[1]:return
        residual=float(np.std(xx[ok]-k*uu[ok]-b));rad=(plane-b)/k
        if not (.324<rad<.523 and residual<.00065):return
        evidence.append((k,b,rad,residual,int(ok.sum())))
    if abs(evidence[0][0]-evidence[1][0])>.006 or abs(evidence[0][2]-evidence[1][2])>.006:return
    k,b=np.mean(np.asarray(evidence)[:,:2],axis=0)
    return dict(radius=float((plane-b)/k),angle=float(np.arctan(k)),pixels=sum(t[4]for t in evidence),
                residual=max(t[3]for t in evidence),layers=evidence)
def sill(x,u,z,plane,bounds):
    """Windowed doors return depth through the pane. Require two independent
    strips of the same moving bottom frame to agree on both angle and pivot."""
    parts=[]
    for lo,hi in ((1.398,1.414),(1.420,1.436)):
        j=(u>.071)&(u<.410)&(x>plane-.269)&(x<plane+.018)&(z>lo)&(z<hi)
        if j.sum()<100 or np.ptp(u[j])<.211:return
        k,b=np.polyfit(u[j],x[j],1)
        for tol in (.006,.001):
            ok=j&(abs(x-k*u-b)<tol)
            if ok.sum()<max(95,.84*j.sum()) or np.ptp(u[ok])<.210:return
            k,b=np.polyfit(u[ok],x[ok],1)
        if not bounds[0]<k<bounds[1]:return
        radius=(plane-b)/k
        err=np.std(x[ok]-k*u[ok]-b)
        if not (.324<radius<.523 and err<.00055):return
        parts.append((float(k),float(b),float(radius),float(err),int(ok.sum())))
    if abs(parts[0][0]-parts[1][0])>.005 or abs(parts[0][2]-parts[1][2])>.006:return
    k,b=np.mean(np.array(parts)[:,:2],axis=0)
    return dict(radius=float((plane-b)/k),angle=float(np.arctan(k)),pixels=sum(t[-1]for t in parts),
                residual=max(t[3]for t in parts),frame_bands=parts)

def frame_sides(x,u,z,plane,bounds,trim=False):
    """Independently estimate the moving front from separated jambs in
    two vertical bands. Both ends must move with the same rigid plane."""
    parts=[]
    bands=((1.4,1.5),(1.6,1.7)) if trim else ((1.397,1.436),(1.465,1.545))
    for lo,hi in bands:
        selection=(u>-.041)&(u<.466)&(x>plane-.269)&(x<plane+.018)&(z>lo)&(z<hi)
        early=selection&(u<.041)
        late=selection&(u>.372)
        if min(early.sum(),late.sum())<42:return
        if trim:
            # A recessed insert can outnumber both strips and corrupt a plane
            # initialized on the whole face. Seed the fit from edge pairs.
            if early.sum()*late.sum()>600000:return
            k=np.median((x[late,None]-x[early])/(u[late,None]-u[early]))
            b=np.median(x[early|late]-k*u[early|late])
        else:
            k=(np.median(x[late])-np.median(x[early]))/(np.median(u[late])-np.median(u[early]))
            b=np.median(x[selection]-k*u[selection])
        for tol in (.006,.002,.0008):
            ok=(early|late)&(abs(x-k*u-b)<tol)
            for region in (early,late):
                sl=region&ok
                if sl.sum()<max(.51*region.sum(),34) or np.ptp(z[sl])<.019:return
            k,b=np.polyfit(u[ok],x[ok],1)
        if not bounds[0]<k<bounds[1]:return
        radius=(plane-b)/k
        error=np.std(x[ok]-k*u[ok]-b)
        if not (.324<radius<.523 and error<.00035):return
        parts.append((float(k),float(b),float(radius),float(error),int((early&ok).sum()),int((late&ok).sum())))
    if abs(parts[0][0]-parts[1][0])>.005 or abs(parts[0][2]-parts[1][2])>.005:return
    k,b=np.mean(np.asarray(parts)[:,:2],axis=0)
    return dict(radius=float((plane-b)/k),angle=float(np.arctan(k)),pixels=sum(t[-1]+t[-2]for t in parts),
                residual=max(t[3]for t in parts),sides=parts)

def notch_support(x,u,z,report,h,side):
    """Cross-check a trimmed moving panel against its measured closed seam."""
    seam=report.get('notch')
    if not seam or not report.get('repeated_strips') or side!=seam['side']:return
    fit=frame_sides(x,u,z,report['plane'],(.17,.437),trim=True)
    if not fit:return
    k,b=np.mean(np.asarray(fit['sides'])[:,:2],axis=0)
    radius=fit['radius']
    c=np.cos(fit['angle'])
    near=radius*(1-c)-c*abs(seam['y']-h['y'])
    evidence=[]
    match=(abs(x-k*u-b)<.0008)&(u>-.080)&(u<.58)
    for low in (1.47,1.54,1.61):
        points=u[match&(z>low)&(z<low+.06)]
        if len(points)<100:return
        a,d=np.quantile(points,[.01,.99])
        if abs(a-near)>.003 or abs(d-radius)>.020:return
        evidence.append((float(a),float(d),len(points)))
    fit.update(projected_seam=float(near),verified_extent=evidence)
    return fit

def _previous(h,side,panel,report):
    fit=plain(h,side,panel,report)
    if fit is not None:return fit
    x,y,z=cloud(panel).reshape(-1,3).T
    u=(y-h['y'])*side
    measured=slab(x,u,z,report['plane'],(.17,.437)) or sill(x,u,z,report['plane'],(.17,.437))
    if measured:return measured
    if not report.get('opposite_sill'):
        if 'opposite_wall' in report.get('first_view',{}).get('stand',{}):
            # A foreground counter can clip the lower strip. Require
            # independent wide upper rows at the original precision.
            other=slab(x,u,z,report['plane'],(.17,.437),upper=True)
            if other and min(row[-1] for row in other['layers'])>=360:
                return dict(other,upper_strips=True)
        return notch_support(x,u,z,report,h,side)
    fit=frame_sides(x,u,z,report['plane'],(.17,.437))
    if fit and abs(fit['radius']-report['opposite_sill'])<.022:return fit
    if fit is not None:return
    trim=frame_sides(x,u,z,report['plane'],(.17,.437),trim=True)
    if trim and abs(trim['radius']-report['opposite_sill'])<.022:
        trim['paired_edges']=True
        return trim
def command(d,ang,mobile):
    return {'action.end_effector_position':np.zeros(3) if mobile else d/max(.062,np.linalg.norm(d)/.26),
       'action.end_effector_rotation':np.zeros(3) if mobile else ang/max(.44,np.linalg.norm(ang)/.24),
       'action.gripper_close':np.ones(1),'action.control_mode':np.array([float(mobile)]),
       'action.base_motion':np.r_[d[:2]/max(.045,np.linalg.norm(d[:2])/.405),0.,0.] if mobile else np.zeros(4)}
def loose(h,side,panel,report,frame):
    """Angle and radius of a panel that has no clean flat face (glass, trim, mullions, partly hidden).
    Candidate lines come from point pairs at equal height. A candidate counts only if the gripped rail, carried
    on that arc, is where the hand is. Among those the one with the widest support wins."""
    x,y,z=cloud(panel).reshape(-1,3).T;p0=report['plane']
    u=(y-h['y'])*side;m=(u>.03)&(u<.47)&(x>p0-.25)&(x<p0+.02)&(z>1.38)&(z<1.76)
    if m.sum()<150:return
    u,x,z=u[m],x[m],z[m];front=p0-h['target_x']+.015
    M=rotation(frame['quat']);d=(hand(panel)+(panel['base']-frame['base'])@M-[h['target_x'],h['y'],h['z']])*[1.,side,0.]
    best=None;bins=np.floor(u/.02).astype(int);rows=np.floor(z/.03).astype(int)
    for a in np.arange(.15,.46,.005):
        for r in np.arange(.33,.525,.005):
            e=d-[front*(1-np.cos(a))-r*np.sin(a),r*(1-np.cos(a))+front*np.sin(a),0.]
            grip=float(np.hypot(e[0],e[1]))
            if grip>.016:continue
            ok=abs(x-(p0-np.tan(a)*(r-u)))<.002
            if ok.sum()<80:continue
            wide=len(np.unique(bins[ok]));tall=len(np.unique(rows[ok]))
            score=min(wide,16)/16+min(tall,10)/10+min(ok.sum(),1500)/1500-grip/.016*.3
            if best is None or score>best[0]:best=(score,a,r,ok,grip,wide,tall)
    if best is None or best[5]<6 or best[6]<3:return
    _,a,r,ok,grip,wide,tall=best;k=np.tan(a);b=p0-k*r
    for tol in(.002,.0012):
        ok=abs(x-k*u-b)<tol
        if ok.sum()<80:break
        k,b=np.polyfit(u[ok],x[ok],1)
    r2=(p0-b)/k;a2=np.arctan(k)
    if abs(a2-a)<.03 and .32<r2<.527:a,r=a2,r2
    return dict(radius=float(r),angle=float(a),pixels=int(ok.sum()),residual=.003,loose=[grip,wide,tall])
def travel(s,h,sign,report,send,grab,frame,prefix='left'):
    origin=frame['base'];M=rotation(frame['quat'])
    est=measure(h,sign,s,report) or loose(h,sign,s,report,frame)
    t=report[prefix]=dict(fit=est,targets=[])
    if est is None:return s,'unsupported panel angle'
    # The measured counter is in front. Check visible geometry near
    # the base and the lateral sweep before a backward arc.
    n=0
    central=0;close=0
    for f in (frame,s):
        x,y,z=cloud(f).reshape(-1,3).T
        band=(z>.65)&(z<1.0)&(x<.149)&(x>-.39)&(sign*y>-.25)&(sign*y<.72)
        obstacles=band&((x>.083)|(abs(y)>.153))
        n+=int(obstacles.sum())
        central+=int((obstacles&(abs(y)<.41)).sum())
        close+=int((obstacles&(abs(y)<.31)&(x<.083)).sum())
    t['sweep_occluders']=n;t['close_occluders']=close
    # The mobile base is .60 m wide. A cabinet wall beside it or a worktop edge in front of it does not block a straight
    # retreat; only the sideways part of the arc must then come from the arm.
    if close:return s,'visible base obstruction'
    t['fixed_chassis']=bool(n)
    a=est['angle'];radius=est['radius'];front=report['plane']-h['target_x']+.015
    start=hand(s)+(s['base']-origin)@M
    def offset(b):
        return np.array([front*(1-np.cos(b))-radius*np.sin(b),
                         sign*(radius*(1-np.cos(b))+front*np.sin(b)),0.])
    ref=start-offset(a)
    if np.linalg.norm(ref-[h['target_x'],h['y'],h['z']])>.022:return s,'support disagrees with grip'
    begin=(s['base']-origin)@M
    last=np.linspace(a,1.527,15)[2];straight=bool(central)and float((ref+offset(last)-begin)[0])<.195
    if straight:t['fixed_chassis']=False;t['straight_retreat']=True
    t['ref']=ref;t['initial']=begin
    for theta in np.linspace(a,1.527,15)[1:3]:
        log=dict(theta=theta);t['targets'].append(log)
        yaw=-sign*theta
        point=ref+offset(theta)
        heading=R.from_matrix(roll.pose([np.cos(yaw),np.sin(yaw),0.],np.pi/2,0.))
        log.update(goal=point)
        prev=False
        distances=[]
        for i in range(31):
            drift=(s['base']-origin)@M
            local=hand(s)
            p=local+drift
            error=point-p
            norm=float(np.linalg.norm(error))
            pose=R.from_quat(s['rot'])*R.from_euler('z',-np.pi/2)
            v=(heading*pose.inv()).as_rotvec()
            angle=float(np.linalg.norm(v));gap=float(s['opening']*.08)
            log.update(reached=p,error=norm,rotation=angle,opened=gap,n=i,base=drift)
            if not .005<gap<.043:return s,'rail lost'
            if (not .156<local[0]<.453 or abs(local[1])>.284 or not 1.45<p[2]<1.68 or abs(error[2])>.024 or
                np.linalg.norm(rotation(s['quat'])-M)>.068 or abs(drift[2])>.017 or np.linalg.norm((drift-begin)[:2])>.61):
                return s,'outside tracked arc'
            if n and(abs(drift[1]-begin[1])>.018 if straight else np.linalg.norm(drift[:2]-begin[:2])>.008):return s,'unexpected base motion'
            if norm>.071 or angle>.287:return s,'arc deviation'
            if norm<.0095 and angle<.064 and not prev:break
            distances.append(norm)
            if i>=22:
                # Reuse slack only with sustained progress and a verified
                # grip. The accuracy gate, poses and native budget do not move.
                if (i==30 or norm>.016 or angle>.025 or not .009<gap<.036 or
                    distances[-5]-norm<.0009 or max(np.diff(distances[-5:]))>.0005):
                    return s,'arc stopped'
                log['extended']=i-21
            base=n==0 and not prev and np.linalg.norm(error[:2])>.013 and angle<.176
            if straight:base=not prev and abs(error[0])>.013 and angle<.176;move=error*[1.,0.,0.]if base else error
            else:move=error
            done,s=send(command(move,v,base),prefix+(' advance' if base else ' follow'))
            if done:return s,'native end'
            prev=base
    return s,'first swing'

def measure(h,side,panel,report):
    fit=_previous(h,side,panel,report)
    if fit is not None or side>=0:return fit
    from cross import repeat,inset_cross
    x,y,z=cloud(panel).reshape(-1,3).T
    u=(y-h['y'])*side
    if report.get('opposite_sill'):
        return inset_cross(x,u,z,report['plane'],report['opposite_sill'])
    if len(report.get('edges',[]))==1:
        return repeat(x,u,z,report,h,side)
    return None
