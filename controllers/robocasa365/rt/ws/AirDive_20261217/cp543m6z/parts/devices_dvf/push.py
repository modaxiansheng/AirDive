"""Move a visible, extended top wire rack towards the counter using the finger pads."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from depth import cloud,hand,rotation
import roll,align
norm=np.linalg.norm
def plan(v,r):
    b=r['alignment']
    fragment=b['fragment']
    delta=b.get('center',b['retreat'])['change']
    dx=fragment['d']-delta[0]
    cloud0=cloud(v).reshape(-1,3)
    if not np.isfinite(cloud0).all():return
    x,y,z=cloud0.T
    top=fragment['top']
    row=(abs(x-dx)<.011)&(abs(z-top)<.009)&(abs(y)<.72)
    if row.sum()<24:return
    height=float(np.median(z[row]));face=float(np.median(x[row]))
    row&=(abs(z-height)<.006)&(abs(x-face)<.007)
    if row.sum()<24:return
    lo,hi=np.quantile(y[row],[.01,.99])
    below=(abs(x-face)<.012)&(y>lo)&(y<hi)&(z<height-.018)&(z>height-.113)
    r.update(face=face,top=height,range=[lo,hi],pixels=int(row.sum()),below=int(below.sum()))
    if (not .36<face<.46 or hi-lo<.14 or np.std(z[row])>.0035
        or np.std(x[row])>.0044 or below.sum()<15 or np.ptp(z[below])<.024):return
    table=(z>.85)&(z<.945)&(x>face+.035)&(x<face+.61)
    pts=cloud0[(x>.10)&(z>height-.093)&(z<1.244)]
    palm,fingers=roll.tool()
    options=[]
    for center in [.209,-.209,.264,-.264,.143,-.143]:
        if not lo+.019<center<hi-.019:continue
        strip=row&(abs(y-center)<.04)
        if strip.sum()<7 or not (min(y[strip])+.013<center<max(y[strip])-.013):continue
        near=table&(abs(y-center)<.105)
        if near.sum()<46:continue
        lip=float(np.quantile(x[near],.02))
        if not .085<lip-face<.43:continue
        for angle,below_top in [(t,d)for d in(.013,.007,.001)for t in(49.,56.,66.,44.,22.,12.)]:
            M=roll.pose(np.r_[1.,0.,0.],np.deg2rad(angle),0.)
            front=(fingers@M.T)[:,0].max()
            p=np.r_[face-front-.026,center,height-below_top]      # the rail meets the pads above their tip, so the hand does not climb over it
            anchor=p.copy();anchor[2]=1.159
            path=[anchor,p]
            rows=[roll.separation(pts,np.vstack((V@M.T+anchor,V@M.T+p)))for V in (palm,fingers)]
            if min(rows)<.012:continue
            # The outer door may stand almost level with the wrist.
            # Check a wrist-centred capsule along the entire descent.
            wrist_delta=pts-(p-.2035*M[:,2])
            wrist_delta[:,2]-=np.clip(wrist_delta[:,2],0,anchor[2]-p[2])
            back_gap=float(norm(wrist_delta,axis=1).min())
            if back_gap<.120:continue
            dz=np.linspace(p[2],anchor[2],61)
            dirs=np.stack([p[0]+dz*0.,center+dz*0.,dz],axis=1)-.2035*M[:,2]-[0.,0.,v['base'][2]+.333]
            rr=dirs@M[:,2]
            joint=np.hypot(rr,norm(dirs-rr[:,None]*M[:,2],axis=1)-.088).min()
            if joint<.24:continue
            wrist_gap=lip-(p[0]-.2035*M[0,2])
            if wrist_gap<.15:continue
            final_angle=max(angle,49.)
            stop=min(lip+.051-front,.659,lip+.2035*np.sin(np.deg2rad(final_angle))-.1205)
            if stop-p[0]<.10:continue
            # A low ledge behind the hand and the worktop in front can
            # require different pitch angles on descent and on the push.
            # Bound wrist clearance on every interpolated segment.
            steps=np.linspace(p[0],stop,1+int(np.ceil((stop-p[0])/.019)))
            tilts=np.interp(steps,[face-.008,stop-.018],[angle,final_angle])
            axes=np.c_[np.sin(np.deg2rad(tilts)),steps*0.,-np.cos(np.deg2rad(tilts))]
            wrist=np.c_[steps,p[1]+steps*0.,p[2]+steps*0.]-.2035*axes
            if np.max(wrist[:,0])>lip-.120:continue
            from scipy.spatial import cKDTree
            tree=cKDTree(pts)
            distances=tree.query(wrist)[0]
            path_gap=np.min(np.minimum(distances[:-1],distances[1:])-.5*norm(np.diff(wrist,axis=0),axis=1))
            if path_gap<.115:continue
            item=dict(center=center,angle=angle,clear=rows,joint=joint,wrist=wrist_gap,counter=lip,stop=stop,
                      front=front,wrist_path=back_gap,push_gap=path_gap,steps=steps,tilts=tilts)
            # For a low face the limiting posture is the folded elbow on
            # descent, well before the wrist comes close to the worktop.
            if height<.71 and joint<.325:continue
            options.append((joint+4.*below_top-.1*abs(center)-.001*abs(angle-56)-.09*(angle<30),path,M,item))
    r['alternatives']=len(options)
    if not options:return
    _,path,M,opt=max(options,key=lambda o:o[0])
    r['chosen']=opt
    return path,M,opt

class Stop(Exception):pass
def run(v,send,grab,budget):
    log={};r={'alignment':log,'stages':[]};ticks=0
    def step(cmd,phase):
        nonlocal ticks
        if ticks>=budget:raise Stop('budget')
        ticks+=1
        return send(cmd,phase)
    frame=align.center(v,step,grab,log,extended=True)
    if frame is None:return dict(r,reason='no verified recentering')
    result=plan(frame,r)
    if result is None:return dict(r,reason='no supported face')
    path,M,opt=result
    pose=R.from_matrix(M);s=frame
    def advance(stage,g,limit,tol,speed,threshold):
        nonlocal s
        log=dict(stage=stage,goal=g);r['stages'].append(log);hist=[];prior=None
        for j in range(limit+1):
            p=hand(s);e=g-p;d=norm(e)
            rv=(pose*(R.from_quat(s['rot'])*R.from_euler('z',-np.pi/2)).inv()).as_rotvec()
            th=norm(rv);opening=s['opening']*.08
            log.update(p=p,d=d,th=th,gap=opening,n=j)
            if not (.115<p[0]<.69 and abs(p[1])<.35 and .552<p[2]<1.372):raise Stop('workspace')
            if norm(rotation(s['quat'])-rotation(frame['quat']))>.061 or norm(s['base']-frame['base'])>.024:raise Stop('stance')
            if stage!='prepare'and opening>.004:raise Stop('load')
            if d<tol and th<threshold and opening<.003:
                if stage!='lower' or (prior is not None and norm(p-prior)<.0015 and d<.005):return
            # At light contact, tiny lateral errors can persist after the
            # longitudinal target has already been reached.
            if (stage=='push' and j>=3 and e[0]<.004 and
                abs(e[2])<.022 and abs(e[1])<.022 and th<.060 and opening<.0018):
                log['along_track']=True
                return
            if j==limit:raise Stop('unreached '+stage)
            hist.append(d+.065*th)
            if j>18 and min(hist[-6:])>min(hist[-15:-6])-.001:raise Stop('blocked '+stage)
            # Do not enter the horizontal stroke with downward momentum.
            velocity=np.zeros(3) if prior is None else p-prior
            prior=p.copy()
            demand=e
            if stage=='lower' and d<.19:
                demand=e-2.25*velocity
                speed=min(speed,.29 if d>.055 else .17)
            if stage=='push':
                demand=e-1.65*velocity
            cmd={'action.end_effector_position':demand/max(.045,norm(demand)/speed),'action.end_effector_rotation':rv/max(.39,th/.34),
                 'action.gripper_close':np.ones(1),'action.base_motion':np.zeros(4),'action.control_mode':np.zeros(1)}
            done,s=step(cmd,stage)
            if done:raise Stop('native end')
    try:
        advance('prepare',path[0],65,.018,.65,.095)
        advance('lower',path[1],149,.009,.58,.05)
        q=path[1].copy()
        for target,angle in zip(opt['steps'][1:],opt['tilts'][1:]):
            q[0]=target
            pose=R.from_matrix(roll.pose(np.r_[1.,0.,0.],np.deg2rad(angle),0.))
            advance('push',q.copy(),24,.007,.24,.065)
        raise Stop('reached end of supported stroke')
    except Stop as e:
        r['reason']=str(e)
    return r
