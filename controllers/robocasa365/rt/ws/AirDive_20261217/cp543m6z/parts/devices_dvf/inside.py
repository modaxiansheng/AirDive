"""Reconstruct the partially released door from RGB-D and the two base poses."""
import numpy as np
from depth import hand,cloud,rotation
import roll

def project(frame,anchor):
    R=rotation(frame['quat']).T@rotation(anchor['quat'])
    base=(np.r_[frame['base'][:2],0.]-np.r_[anchor['base'][:2],0.])@rotation(anchor['quat'])
    return cloud(frame).reshape(-1,3)@R+base,base,R

def locate(w,v,left,right,sign,plane,previous,log):
    points,base,R=project(w,v)
    if not np.isfinite(points).all():return
    x,y,z=points.T;d=left['y']
    u=(y-d)*sign
    # After the first arc, only the front layer of the tilted panel is in this strip.
    region=(u>.07)&(u<.396)&(z>1.397)&(z<1.476)&(x>plane-.269)&(x<plane+.004)
    if 'frame_bands' in previous or 'sides' in previous:
        from arc import sill
        s=sill(x,u,z,plane,(.304,.877))
        if s is None and 'sides'in previous:
            from arc import frame_sides
            s=frame_sides(x,u,z,plane,(.304,.877))
        log['auxiliary_surface']=s
        if s is None:return
        k=np.tan(s['angle']);b=plane-k*s['radius']
        top=1.436
        region=(u>.07)&(u<.396)&(z>1.397)&(z<top)&(abs(x-k*u-b)<.002)
        if 'sides'in s:
            region=(u>-.041)&(u<.466)&(z>1.397)&(z<top)&(abs(x-k*u-b)<.001)
    elif 'layers' in previous:
        from arc import slab
        s=slab(x,u,z,plane,(.304,.877))
        if s is None:
            # A protruding frame can interrupt the middle strip. Cross-check
            # the same plane below the handles and above their fasteners.
            s=slab(x,u,z,plane,(.304,.877),lower=True)
            log['alternate_bands']=True
        log['auxiliary_surface']=s
        if s is None:return
        k=np.tan(s['angle']);b=plane-k*s['radius']
        top=1.745
        region=(u>.07)&(u<.396)&(z>1.397)&(z<top)&(abs(x-k*u-b)<.002)
    elif region.sum()<100:
        top=min(1.525,left['z']-.06)
        if top<=1.476:return
        region=(u>.07)&(u<.396)&(z>1.397)&(z<top)&(x>plane-.269)&(x<plane+.004)
    else:top=1.476
    n=int(region.sum());log.update(count=n,base=base,top=top)
    if n<100 or np.ptp(u[region])<.17:return
    i=region
    for t in [.008,.002]:
        k,b=np.polyfit(u[i],x[i],1)
        i=region&(abs(x-k*u-b)<t)
        log.update(slope=k,inside=int(i.sum()),offset=b)
        if i.sum()<max(95,.72*n) or np.ptp(u[i])<.16:return
    a=float(np.arctan(k))
    if not .295<a<.720:return
    # Intersecting two front faces gives the pivot up to the unknown panel thickness.
    rad=(plane-b)/k
    log.update(angle=a,raw_radius=rad)
    if not .324<rad<.523 or abs(previous['radius']-rad)>.017:return
    normal=np.r_[np.cos(a),-sign*np.sin(a),0.]
    tangent=np.r_[-np.sin(a),-sign*np.cos(a),0.]
    hinge=np.r_[plane+.015,d+sign*(rad-.015*np.tan(a*.5)),0.]
    middle=right['edge_y'] if 'edge_y' in right else (left['y']+right['y'])*.5
    reach=(hinge[1]-middle)*sign
    edge=hinge+reach*tangent-.015*normal
    pred=(points-hinge)@normal;span=(points-hinge)@tangent
    face=(abs(pred+.015)<.0025)&(span>0)&(span<reach+.08)&(z>1.397)&(z<top)
    last=np.quantile(span[face],.999) if face.any() else None
    log.update(hinge=hinge,reach=reach,edge=edge,extent=last)
    if 'layers' in previous and last is not None and .035<reach-last<.115:
        # Accept a raised border only if two independent bands of its
        # surface are parallel to the panel, all the way to the free edge.
        offset=pred+.015
        border=(span>last-.01)&(span<reach+.08)&(offset<-.005)&(offset>-.018)
        checks=log['raised_border']=[]
        for low,high in ((1.405,1.488),(1.625,1.745)):
            m=border&(z>low)&(z<high)
            if m.sum()<60:return
            depth=np.median(offset[m])
            aligned=m&(abs(offset-depth)<.001)
            if aligned.sum()<.60*m.sum() or np.ptp(span[aligned])<.04:return
            lo,hi=np.quantile(span[aligned],[.025,.995])
            if lo>last+.032 or abs(hi-reach)>.022:return
            checks.append((lo,hi,depth))
        if abs(checks[0][1]-checks[1][1])>.006 or abs(checks[0][2]-checks[1][2])>.001:return
        last=np.mean([row[1]for row in checks])
    if not .398<reach<.583 or last is None or abs(last-reach)>.022:return
    return points,base,R,a,normal,tangent,hinge,reach,edge

def from_grip(w,v,left,right,sign,plane,prior):
    points,base,R=project(w,v);points=points[np.isfinite(points).all(1)];a=float(prior['theta']);rad=float(prior['radius']);d=left['y']
    normal=np.r_[np.cos(a),-sign*np.sin(a),0.];tangent=np.r_[-np.sin(a),-sign*np.cos(a),0.]
    hinge=np.r_[plane+.015,d+sign*(rad-.015*np.tan(a*.5)),0.]
    middle=right['edge_y'] if 'edge_y' in right else (left['y']+right['y'])*.5
    reach=(hinge[1]-middle)*sign
    if not .36<reach<.60:return
    return points,base,R,a,normal,tangent,hinge,reach,hinge+reach*tangent-.015*normal

def waypoints(info,sign,height=1.445,yaw=1.69):
    cloud,base,U,a,normal,tangent,hinge,reach,edge=info
    world=[]
    def add(name,s,t):
        P=hinge+(reach+s)*tangent+t*normal+np.r_[0.,0.,height]
        world.append((name,P))
    # Round the free edge, then slide parallel to the door on its inside.
    add('outside',.091,-.060)
    add('enter',.091,.047)
    add('cross',.004,.047)
    add('behind',-.042,.047)
    axis=np.r_[np.cos(yaw),sign*np.sin(yaw),0.]
    M=roll.pose(axis,np.pi/2,sign*np.pi/2)
    return world,M

def clearances(info,world,M):
    q=info[0]
    H,F=roll.tool()
    return [tuple(roll.separation(q,np.vstack([V@M.T+p,V@M.T+r])) for V in (H,F))for (_,p),(_,r)in zip(world,world[1:])]

def mount(pt,q,v):
    # Reject self-points only on the wrist flange, with a redundant
    # free-space witness from the last registered stationary-base view.
    keep=(np.linalg.norm(pt[:,:2],axis=1)<.045)&(pt[:,2]>-.137)&(pt[:,2]<-.102)&(q[:,0]<.045)
    result=np.zeros(len(q),bool)
    if v is None or not keep.any():return result
    world=q[keep]@rotation(v['quat']).T+np.r_[v['base'][:2],0.]
    cam=(world-v['T'][:3,3])@v['T'][:3,:3]
    uv=(cam@v['K'].T)[:,:2]/np.maximum(cam[:,2:],1e-3)
    x,y=np.rint(uv).astype(int).T
    a=v['depth']
    ok=(x>0)&(y>0)&(x<a.shape[1]-1)&(y<a.shape[0]-1)&(cam[:,2]>.03)
    idx=np.flatnonzero(ok)
    vals=np.stack([a[y[idx]+j,x[idx]+i]for j in (-1,0,1)for i in (-1,0,1)])
    result[np.flatnonzero(keep)[idx]]=np.all(np.isfinite(vals)&(vals>cam[idx,2]+.10),axis=0)
    return result

def witnessed(pt,q,palm,w,v,before,rot,eq):
    """The edge of a palm can cover only part of a depth pixel.
    Require a palm intersection within that pixel AND an earlier clear ray
    before the hand moved to its current position."""
    eligible=np.zeros(len(q),bool)
    if before is None or v is None:return eligible
    # Only check where the centre misses a known palm surface by less
    # than the width of a single depth pixel. Never mask finger contacts.
    idx=np.flatnonzero(~palm & (pt[:,2]<-.032) & (pt[:,2]>-.13) &
                       (np.abs(pt[:,0])<.105) & (np.abs(pt[:,1])<.033))
    if not len(idx):return eligible
    world=q[idx]@rotation(v['quat']).T+np.r_[v['base'][:2],0.]
    old=(world-before['T'][:3,3])@before['T'][:3,:3]
    uv=(old@before['K'].T)[:,:2]/np.maximum(old[:,2:],1e-5)
    x,y=np.rint(uv).astype(int).T
    dep=before['depth']
    good=(x>0)&(x<dep.shape[1]-1)&(y>0)&(y<dep.shape[0]-1)&(old[:,2]>.10)
    valid=np.flatnonzero(good)
    sample=np.stack([dep[y[valid]+i,x[valid]+j] for i in (-1,0,1) for j in (-1,0,1)])
    good[valid]=np.all(np.isfinite(sample)&(sample>old[valid,2]+.15),axis=0)
    cam=(world-w['T'][:3,3])@w['T'][:3,:3]
    d=cam[:,2:];bounded=(d[:,0]>.15)&(d[:,0]<1.1)
    T=np.linalg.inv(w['K']).T@w['T'][:3,:3].T@rotation(v['quat'])@rot
    hit=np.zeros(len(idx),bool)
    for a in (-.5,.5):
        for b in (-.5,.5):
            edge=pt[idx]+d*(np.r_[a,b,0.]@T)
            hit|=np.max(edge@eq[:,:3].T+eq[:,3],axis=1)<.0005
    eligible[idx]=hit & bounded & good
    if eligible.sum()>48:eligible[:]=False
    return eligible

def align_margin(info,world,M,w,v=None,history=None):
    """Check swept alignment against the extra view, excluding the observed tool itself."""
    from scipy.spatial.transform import Rotation
    from scipy.spatial import ConvexHull
    q,base,U=info[:3]
    p=hand(w)@U+base
    q=q[np.linalg.norm(q-p,axis=1)<.48]
    cur=Rotation.from_matrix(U.T)*Rotation.from_quat(w['rot'])*Rotation.from_euler('z',-np.pi/2)
    final=Rotation.from_matrix(M)
    rv=(final*cur.inv()).as_rotvec()
    H,F=roll.tool()
    pt=(q-p)@cur.as_matrix()
    eq=ConvexHull(H).equations
    # The gripper sees itself. A pixel on its rim can land several millimetres off the model, by an amount that depends
    # on the renderer, so everything within 12 mm of the measured hand counts as the hand. Fingers are closed here.
    palm=(np.max(pt@eq[:,:3].T+eq[:,3],axis=1)<.012)
    ef=ConvexHull(F).equations;palm|=(np.max(pt@ef[:,:3].T+ef[:,3],axis=1)<.006)
    palm|=(np.linalg.norm(pt[:,:2],axis=1)<.075)&(pt[:,2]>-.26)&(pt[:,2]<-.095)
    palm|=mount(pt,q,v)
    if history is not None:
        anchor,before,log=history
        if isinstance(before,tuple):
            per_view=[]
            for view in before:
                rim=witnessed(pt,q,palm,w,anchor,view,cur.as_matrix(),eq)
                palm|=rim
                ring=flange_support(pt,q,palm,w,anchor,view,cur.as_matrix())
                palm|=ring
                per_view.append([int(rim.sum()),int(ring.sum())])
            log['flange_and_palm_evidence']=per_view
            log['palm_border']=sum(it[0]for it in per_view)
        else:
            extra=witnessed(pt,q,palm,w,anchor,before,cur.as_matrix(),eq)
            log['palm_border']=int(extra.sum())
            palm|=extra
    keep=q[~palm]
    gap=.02;N=64
    vector=world[0][1]-p
    bound=(np.linalg.norm(vector)+np.linalg.norm(rv)*max(np.linalg.norm(H,axis=1)))/(2*N)
    for f in np.linspace(0,1,N+1):
        R=(Rotation.from_rotvec(rv*f)*cur).as_matrix()
        for V in [H,F]:gap=min(gap,roll.separation(keep,V@R.T+p+f*vector)-bound)
    return gap,int(palm.sum())

def sequence(w,v,h,other,sign,plane,prior,log,before=None,confirm=None):
    info=locate(w,v,h,other,sign,plane,prior,log)
    if not info and 'theta' in prior:
        # The panel is not seen well enough. The hand held the rail during the arc, so its own path gives the angle.
        info=from_grip(w,v,h,other,sign,plane,prior);log['from_grip']=info is not None
    if not info:return
    points,base,U,a,n,t,hinge,reach,edge=info
    world,M=waypoints(info,sign)
    gap,count=align_margin(info,world,M,w,v if sign<0 else None)
    reference=before if before is not None else confirm
    if gap<.008 and reference is not None:
        log['prior_alignment']=gap
        gap,count=align_margin(info,world,M,w,v if sign<0 else None,(v,reference,log))
    if gap<.008 and 'auxiliary_surface' in log and count<=5000:
        # First rotate below the occluding edge. Verify both the complete
        # approach and the extra vertical translation on the same view.
        log['direct_alignment']=gap
        for height in (1.392,1.345,1.29):
            turn=world[0][1].copy()
            turn[2]=height
            alt=[('low approach',turn)]+world
            g,num=align_margin(info,alt,M,w,v if sign<0 else None)
            if g<.008 or num>800 or np.min(clearances(info,alt,M))<.013:continue
            gap,count,world=g,num,alt
            log['approach_height']=height
            break
    # If the last transition reaches too far behind the door, shorten
    # only its normal part. Check palm, fingertips and every connecting
    # segment again. Do not move the pivot or relax any clearance.
    bound=(world[-1][1]-base)@U.T
    if world[-1][0]=='behind' and .531<=bound[0]<.544:
        for delta in (.009,.012,.015):
            end=world[-1][1]-delta*n
            if ((end-base)@U.T)[0]>=.529:continue
            option=world[:-1]+[('behind',end)]
            if np.min(clearances(info,option,M))>=.013:
                world=option;log['shorter_inside_m']=delta
                break
    clear=clearances(info,world,M)
    log.update(alignment=gap,palm=count,gaps=clear)
    if gap<.002 or np.min(clear)<.006 or count>5000:return
    yaw=sign*1.69-np.arctan2(U[0,1],U[0,0])
    targets=[]
    for stage,p in world:
        targets.append((stage,(p-base)@U.T))
    # The closed fingertips meet the inside face. Only the visible arc is used.
    H,F=roll.tool()
    margins=[]
    for b in np.linspace(a,1.535,33):
        axis=np.r_[np.cos(b),-sign*np.sin(b),0.]
        tangent=np.r_[-np.sin(b),-sign*np.cos(b),0.]
        palm=np.min(H@M.T@axis);finger=np.min(F@M.T@axis)
        margins.append(palm-finger)
        goal=hinge+(reach-.042)*tangent+(.009-finger)*axis+np.r_[0.,0.,1.445]
        targets.append(('push',(goal-base)@U.T))
    log.update(margin=float(min(margins)),yaw=yaw)
    if min(margins)<.009:return
    if sign>0 and before is not None:
        # Near a side wall the final arc can leave the safe arm volume.
        # Stop after the last supported sample, provided that only the
        # final one or two samples are lost. Native scoring still decides.
        if abs(targets[-1][1][1])>=.373:
            for _ in range(2):
                if abs(targets[-1][1][1])<.373:break
                targets.pop()
                log['trimmed_tail']=log.get('trimmed_tail',0)+1
    if any(not (.14<q[0]<.531 and abs(q[1])<.373)for _,q in targets):return
    return yaw,targets

def flange_support(pt,q,palm,w,v,before,rot):
    """Confirm a projected flange boundary against a registered earlier clear ray.
    Same 45 mm radial model and axial interval as mount. Unknown rays stay obstacles."""
    out=np.zeros(len(q),bool)
    if before is None:return out
    idx=np.flatnonzero((~palm)&(q[:,0]<.045)&(pt[:,2]>-.142)&(pt[:,2]<-.097)&
                       (np.linalg.norm(pt[:,:2],axis=1)<.050))
    if not len(idx):return out
    world=q[idx]@rotation(v['quat']).T+np.r_[v['base'][:2],0.]
    old=(world-before['T'][:3,3])@before['T'][:3,:3]
    uv=(old@before['K'].T)[:,:2]/np.maximum(.001,old[:,2:])
    x,y=np.rint(uv).astype(int).T
    dep=before['depth']
    ok=(x>0)&(y>0)&(x<dep.shape[1]-1)&(y<dep.shape[0]-1)&(old[:,2]>.10)
    j=np.flatnonzero(ok)
    if not len(j):return out
    crop=np.stack([dep[y[j]+a,x[j]+b]for a in (-1,0,1)for b in (-1,0,1)])
    ok[j]=np.all(np.isfinite(crop)&(crop>old[j,2]+.15),axis=0)
    d=((world-w['T'][:3,3])@w['T'][:3,:3])[:,2:]
    ok&=(d[:,0]>.15)&(d[:,0]<1.1)
    T=np.linalg.inv(w['K']).T@w['T'][:3,:3].T@rotation(v['quat'])@rot
    hit=np.zeros(len(idx),bool)
    for a,b in [(0.,0.),(-.5,-.5),(-.5,.5),(.5,-.5),(.5,.5)]:
        edge=pt[idx]+d*(np.r_[a,b,0.]@T)
        hit|=(np.linalg.norm(edge[:,:2],axis=1)<.045)&(edge[:,2]>-.137)&(edge[:,2]<-.102)
    out[idx]=hit&ok
    return out
