"""Look for a narrow raised arch when a compact head leaves no clear lower lip."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from depth import rotation,hand,cloud
import roll

def proposal(f,r):
    if r.get('direction')not in (1.,-1.) or not .168<r.get('span',0)<.237:return
    d=r['direction'];surface=r['surface']
    pts=cloud(f).reshape(-1,3);x,y,z=pts.T
    if not np.isfinite(pts).all():return
    high=(x>.338)&(x<.577)&(abs(y-r['mid'])<.15)&(z>surface+.296)&(z<surface+.391)
    if high.sum()<63:return
    lo,hi=np.quantile(pts[high],[.005,.995],axis=0)
    center=(lo+hi)*.5
    out=r['arch']=dict(pixels=int(high.sum()),width=hi[0]-lo[0],length=hi[1]-lo[1],peak=hi[2])
    if not (.006<hi[0]-lo[0]<.021 and .124<hi[1]-lo[1]<.206 and
            .315<hi[2]-surface<.35 and abs(center[1]-r['mid'])<.036):return
    ridge=y[high&(z>hi[2]-.015)]
    if len(ridge)<23:return
    u=float(np.median(ridge))
    if abs(u-center[1])>.032 or np.ptp(ridge)<.072:return
    target=np.r_[center[0],u+d*.016,hi[2]-.022]
    ln=np.abs(y-target[1])<.032
    pad=ln&(abs(x-target[0])<.051)&(z>target[2]-.019)&(z<hi[2]+.083)
    if pad.sum()<25 or np.max(abs(x[pad]-target[0]))>.013:return
    a=np.array([0.,-1.,0.]);M=roll.pose(a,0.,0.)
    pose=(Rot.from_quat(f['rot'])*Rot.from_euler('z',-np.pi/2)).as_matrix()
    if np.sum(pose[:,:2]*M[:,:2])<0:M=M@np.diag([-1.,-1.,1.])
    P,F=roll.tool()
    approach=target+[0.,0.,.105]
    bridge=np.r_[.291,target[1],approach[2]]
    sweeping=[]
    for pair in np.split(F,2):
        sign=np.sign(pair[:,0].mean())
        spreading=np.vstack([pair+np.r_[sign*s,0.,0.]for s in (.036,.041)])
        sweeping.append(spreading)
    clearance=[]
    # All measured points, open hand, both segments fully swept.
    for V in [P,*sweeping]:
        for A,B in [(bridge,approach),(approach,target)]:
            clearance.append(roll.separation(pts,np.vstack([V@M.T+A,V@M.T+B])))
    out.update(target=target,clearance=clearance)
    if min(clearance)<.008:return
    return dict(target=target,orient=M,bridge=bridge,approach=approach)

def follow(f,b,send,r,grab):
    s=f;steps=r['arch']['stages']=[]
    def servo(name,point,M,close,limit,pos,angle,hold=0):
        nonlocal s
        rec=dict(stage=name,target=point);steps.append(rec)
        goal=Rot.from_matrix(M)
        for i in range(limit+1):
            p=hand(s);error=point-p;dist=np.linalg.norm(error)
            rot=Rot.from_quat(s['rot'])*Rot.from_euler('z',-np.pi/2)
            rv=(goal*rot.inv()).as_rotvec();th=np.linalg.norm(rv)
            aperture=s['opening']*.08
            rec.update(p=p,n=i,angle=th,dist=dist,aperture=aperture)
            if not (.135<p[0]<.555 and abs(p[1])<.375 and 1.10<p[2]<1.47):return 'arch workspace'
            if np.linalg.norm((s['base']-f['base'])[:2])>.021 or np.linalg.norm(rotation(f['quat'])-rotation(s['quat']))>.053:return 'base drift'
            if name=='carry' and not .005<aperture<.025:return 'arch released'
            if i>=hold and dist<pos and th<angle:return
            if i==limit:return 'unreached '+name
            speed=.28 if name in ('surround','grip','carry') else .77
            cmd={'action.end_effector_position':error/max(.051,dist/speed),
                 'action.end_effector_rotation':rv/max(.45,th/.32),
                 'action.gripper_close':np.array([float(close)]),'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)}
            terminal,s=send(cmd,'arch '+name)
            if terminal:return 'native end'
    t=b['target'];U=b['orient'];direction=r['direction']
    x,y,z=cloud(f).reshape(-1,3).T
    corridor=(x>.21)&(x<.37)&(y>-.37)&(y<max(t[1],0)+.11)&(z>1.277)&(z<1.49)
    if corridor.any():return 'crowded bridge'
    for name,pt,closed,n,tol,ang,hold in [
       ('align',b['bridge'],False,83,.014,.066,0),
       ('above',b['approach'],False,51,.007,.04,0),
       ('surround',t,False,50,.004,.052,0),
       ('grip',t,True,26,.009,.062,15)]:
        if name=='surround' and s['opening']<.915:return 'grip not open'
        why=servo(name,pt,U,closed,n,tol,ang,hold)
        if why:return why
    if not .005<s['opening']*.08<.025:return 'no thin grip'
    origin=hand(s)
    # Follow a vertical arc with the opening axis along the observed thin dimension.
    length=r['span']
    y0=float(np.clip(direction*origin[1]-(r['rear']+.21*length),.057,.103))
    height=float(np.clip(origin[2]-r['surface']-.209,.070,.126))
    r['arch']['lever']=[y0,height]
    samples=[origin]
    for a in np.linspace(0,1.64,33)[1:13]:
        move=Rot.from_rotvec([direction*a,0.,0.])
        goal=origin+(move.as_matrix()-np.eye(3))@np.r_[0.,direction*y0,height]
        if np.linalg.norm(goal-hand(s))>.034:return 'arch arc mismatch'
        why=servo('carry',goal,move.as_matrix()@U,True,15,.008,.079)
        if why:return why
        samples.append(hand(s))
    # Estimate the local radius from the tool's own observed travel while held.
    fit=circle(np.stack(samples),direction,r['surface'])
    if fit is None:return 'uncertain rotation centre'
    r['arch']['circle']=fit
    grab('inclined')
    now=hand(s)
    u=np.array([0.,direction*fit['y'],fit['z']])
    previous=None
    for increment in np.arange(.042,1.515,.042):
        goal=now+(Rot.from_rotvec([direction*increment,0.,0.]).as_matrix()-np.eye(3))@u
        if np.linalg.norm(goal-hand(s))>.026 or not (1.116<goal[2]<1.398 and abs(goal[1])<.33):
            if previous is not None and goal[2]<=1.116 and previous[0][2]>1.116 and abs(goal[1])<.33:
                # Converge on the last safe waypoint. Never issue the forbidden point.
                if .003<np.linalg.norm(previous[0]-hand(s))<.0081:
                    r['arch']['last_safe']=previous[0]
                    why=servo('carry',previous[0],previous[1],True,5,.003,.079)
                    if why:return why
            return 'fitted travel limit'
        theta=max(a,fit['angle']+increment+.19)
        G=Rot.from_rotvec([direction*theta,0.,0.]).as_matrix()@U
        previous=goal,G
        why=servo('carry',goal,G,True,15,.008,.079)
        if why:
            if why not in ('native end','base drift','arch workspace'):grab('last')
            return why
    return 'arch exhausted'

def circle(samples,direction,surface):
    if len(samples)!=13 or not np.isfinite(samples).all() or np.ptp(samples[:,0])>.007:return
    local=(samples[:,1:]-samples[0,1:])*[direction,1.]
    if np.any(np.diff(local[:,0])>0.) or not -.096<local[-1,0]<-.046:return
    A=2*local[1:]
    if np.linalg.cond(A)>65:return
    c=np.linalg.lstsq(A,-(local[1:]**2).sum(1),rcond=None)[0]
    if not (.05<c[0]<.156 and .118<c[1]<.28 and samples[0,2]-c[1]>surface+.021):return
    norms=np.linalg.norm(local+c,axis=1)
    if np.ptp(norms)>.0035:return
    last=c+local[-1]
    angle=np.arctan2(last[1],last[0])-np.arctan2(c[1],c[0])
    if not .15<angle<.54:return
    return dict(y=last[0],z=last[1],initial=c,angle=angle,radial_range=np.ptp(norms))
