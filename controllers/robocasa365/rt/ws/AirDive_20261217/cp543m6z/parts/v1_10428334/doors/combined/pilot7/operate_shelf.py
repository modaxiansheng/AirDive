"""Measure a tall container from the shoulder camera, verify the complete route and execute bounded approach and transport."""
import numpy as np
from depth import hand,rotation,cloud
from geometryK import review
def ready(frame):
    c=cloud(frame)
    a=c.reshape(-1,3)
    x,y,z=a.T
    # Require measured countertop support for the requested transfer.
    table=frame['table_z']
    if not .8<table<1.05 or not np.isfinite(a).all():return False,[0,0]
    upper=(np.abs(z-table)<.012)&(x>.28)&(x<1.0)&(np.abs(y)<.82)
    # Count points in the lateral path of the chassis separately from
    # surfaces beneath the raised hand. Check low and high geometry before moving.
    swept=((x<.112)&(x>.005)&(z>.65)&(z<1.075))|((x<.295)&(x>.07)&(z>.995)&(z<1.22))
    near=swept&(y<-.10)&(y>-.41)
    counts=[int(upper.sum()),int(near.sum())]
    return counts[0]>450 and counts[1]<120,counts
def arm(delta):
    p=np.array(delta)
    return dict(zip(('action.end_effector_position','action.end_effector_rotation','action.gripper_close',
                     'action.control_mode','action.base_motion'),(p/max(.055,np.linalg.norm(p)),np.zeros(3),np.zeros(1),np.zeros(1),np.zeros(4))))
def run(instruction,v,send,grab,budget):
    if 'from the counter' not in instruction.lower()or 'in the cabinet'not in instruction.lower():return dict(reason='instruction')
    p=hand(v)
    ok,support=ready(v)
    if not(ok and .14<p[0]<.36 and abs(p[1])<.15 and 1.19<p[2]<1.40):return dict(reason='initial')
    from re import search
    if not search(r'\b(wine|bottle)\b',instruction.lower()):return dict(reason='unsupported object')
    scene=review(v,None)
    offers=[o for o in scene['proposals']if o['typ']=='tall'and o.get('endpoint',{}).get('eligible')and o.get('floor_gap',0.)>=.005]
    if len(offers)!=1:return dict(reason='no unique route',n=len(offers))
    rec=dict(support=support,hand0=p,opening=float(v['opening']))
    c=cloud(v).reshape(-1,3)
    count=int(np.sum((np.abs(c[:,1])<.12)&(c[:,0]>.05)&(c[:,0]<.326)&(c[:,2]>1.01)&(c[:,2]<p[2]-.03)))
    if count:return dict(rec,reason='tuck blocked',count=count)
    z=np.array([.178,0.,1.128])
    s=v
    for t in range(28):
        if np.linalg.norm(p-z)<.035:break
        done,s=send(arm(z-p),'clear view')
        if done:return dict(rec,reason='native end')
        p=hand(s)
        if np.linalg.norm(v['base']-s['base'])>.012 or np.linalg.norm(rotation(s['quat'])-rotation(v['quat']))>.035:return dict(rec,reason='base moved')
    rec.update(final=p,aperture=float(s['opening']))
    if not (.10<p[0]<.244 and abs(p[1])<.075 and 1.065<p[2]<1.186):return dict(rec,reason='unconfirmed clearance')
    view=grab('parked')
    if s['opening']<.95:return dict(rec,reason='not open')
    ok,rec['support2']=ready(view)
    if not ok or abs(view['table_z']-v['table_z'])>.012:return dict(rec,reason='support changed')
    return shift(v,view,send,grab,rec,offers[0])

def corridor(v,sign):
    p=cloud(v).reshape(-1,3)
    if not np.isfinite(p).all():return None
    x,y,z=p.T
    return int(((x>.05)&(x<.34)&(z>1.01)&(z<1.70)&(sign*y>.111)&(sign*y<.332)).sum())

def shift(a,p,send,grab,r,o):
    counts=[(side,corridor(a,side),corridor(p,side))for side in (-1,1)]
    free=[s for s,x,y in counts if x==y==0]
    r.update(corridors=counts)
    if len(free)!=1 or not .95<=p['opening']<=1.02:return dict(r,reason='ambiguous')
    side=free[0];s=p
    center=hand(s)
    if abs(center[1])>.02:return dict(r,reason='off center')
    for target,k,name in [(center+[0.,side*.18,0.],33,'show'),(center,32,'return')]:
        for _ in range(k):
            u=hand(s)
            move=side*(u[1]-center[1])
            if not(.10<u[0]<.244 and 1.065<u[2]<1.186 and -.025<=move<=.208):return dict(r,reason='outside protected reach')
            if np.linalg.norm((u-center)[[0,2]])>.024 or np.linalg.norm(a['base']-s['base'])>.012 or np.linalg.norm(rotation(a['quat'])-rotation(s['quat']))>.035:return dict(r,reason='drift')
            if s['opening']<.95:return dict(r,reason='aperture')
            delta=target-u
            if np.linalg.norm(delta)<.012:break
            done,s=send(arm(delta*min(1.,.026/np.linalg.norm(delta))),name)
            if done:return dict(r,reason='native end')
        else:return dict(r,reason='time')
        r[name]=u
        if name=='show':
            side_view=grab('side');s=side_view
            for dz,key in ((.22,'rise'),(.0,'down')):
                target=center+np.array([0.,side*.18,dz])
                for _ in range(46):
                    u=hand(s);d=side*(u[1]-center[1])
                    lateral=np.linalg.norm((u-target)[:2])
                    if not(.10<u[0]<.244 and 1.065<u[2]<1.402 and .15<d<=.208):return dict(r,reason='vertical limits')
                    if lateral>.024 or np.linalg.norm(a['base']-s['base'])>.012 or np.linalg.norm(rotation(a['quat'])-rotation(s['quat']))>.035:return dict(r,reason='vertical drift')
                    if s['opening']<.95:return dict(r,reason='opening dropped')
                    delta=target-u
                    if np.linalg.norm(delta)<.012:break
                    done,s=send(arm(delta*min(1.,.026/np.linalg.norm(delta))),key)
                    if done:return dict(r,reason='native end')
                else:return dict(r,reason='vertical time')
                r[key]=u
                if key=='rise':
                    high_view=grab('high');s=high_view
    return advance((a,p,side_view,high_view),s,o,send,r)

"""Keep the fingers open during approach and measure the available travel."""
from depth import hand,rotation
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from geometryK import review,screen,open_clear,orientation,world,shape
def pose(s):
    return rotation(s['quat'])@(Rotation.from_quat(s['rot'])*Rotation.from_euler('z',-np.pi/2)).as_matrix()

def visible_sweep(v,target,R,points):

    start=v['hand'];Q=pose(v);offset=target-start
    dR=Rotation.from_matrix(R@Q.T).as_rotvec()
    radius=np.linalg.norm(offset)+.38*np.linalg.norm(dR)
    # A point on the moving palm can move at most 4 mm in one sample interval.
    count=1+int(np.ceil(radius/.004))
    shape_eq=np.asarray(shape['eq'])
    meshes=screen.__globals__['vertices']()
    hulls=[ConvexHull(m).equations for m in meshes]
    points=points[np.linalg.norm(points-start,axis=1)<.56+np.linalg.norm(offset)]
    orig=(points-start)@Q
    keep=np.ones(len(points),bool)
    for hull in hulls:
        keep&=(orig@hull[:,:3].T+hull[:,3]).max(1)>1e-6
    points=points[keep]
    info=dict(removed=int((~keep).sum()),intervals=count-1,start=start,goal=target,angle=float(np.linalg.norm(dR)),initial=Q)
    from scipy.spatial import cKDTree
    tree=cKDTree(points)
    for i,f in enumerate(np.linspace(0.,1.,count)):
        mid=start+offset*f
        A=Rotation.from_rotvec(dR*f).as_matrix()@Q
        axis=-A[:,2]
        idx=tree.query_ball_point(mid+axis*shape['zm'],shape['rm']+.0125)
        if idx:
            arm=points[idx]-mid
            a=arm@axis
            radial=np.linalg.norm(arm-a[:,None]*axis,axis=1)
            hits=(np.c_[radial,a]@shape_eq[:,:2].T+shape_eq[:,2]).max(1)<.0125
            if hits.any():
                return dict(info,reason='wrist',sample=i,n=int(hits.sum()),offset_mm=(1000*np.median(arm[hits],axis=0)).round(2).tolist())
        local=(points[tree.query_ball_point(mid,.19)]-mid)@A
        for j,(m,h)in enumerate(zip(meshes,hulls)):
            test=local[np.all((local>m.min(0)-.007)&(local<m.max(0)+.007),axis=1)]
            if not len(test):continue
            gap=(test@h[:,:3].T+h[:,3]).max(1)
            if gap.min()<.007:return dict(info,reason='hand',mesh=j,sample=i,n=int((gap<.007).sum()),minimum=float(gap.min()))
    return dict(info,reason='clear')

from scipy.ndimage import minimum_filter
def points(v):
 idx=np.isfinite(v['depth'])&(v['depth']>.1)&(v['depth']<2.5)
 return world(v)[idx]*.001
def diff(x,v,span):
 c=(x-v['T'][:3,3])@v['T'][:3,:3]
 uv=c@v['K'].T
 u,w=np.rint(uv[:,:2]/uv[:,2,None]).astype(int).T
 z=minimum_filter(v['depth'],size=span,mode='constant',cval=0)
 ok=(u>=0)&(u<z.shape[1])&(w>=0)&(w<z.shape[0])&(c[:,2]>.1)
 depth=z[w.clip(0,z.shape[0]-1),u.clip(0,z.shape[1]-1)]
 return ok&(depth<2.5)&(depth>c[:,2]+.01)

def fuse(frames):
    retained=[];counts=[]
    for i,fr in enumerate(frames):
        cloud=points(fr)
        valid=(np.linalg.norm(cloud-fr['hand'],axis=1)<.41)
        proven=np.zeros(len(cloud),bool)
        for j,other in enumerate(frames):
            if i==j:continue
            proven |=diff(cloud,other,3)
        drop=valid&proven
        retained.append(cloud[~drop])
        counts.append(int(drop.sum()))
    return np.concatenate(retained),counts

def advance(frames,s,o,send,r):
    for fr in frames[1:]:
        t=fr['T'];q=frames[0]['T']
        if (np.linalg.norm(q[:3,3]-t[:3,3])>.001 or
            np.linalg.norm(q[:3,:3]-t[:3,:3])>.0024 or
            not np.allclose(frames[0]['K'],fr['K']) or
            not np.isfinite(fr['depth']).all() or abs(fr['table_z']-frames[0]['table_z'])>.012):
            return dict(r,reason='camera mismatch')
    pc,r['occlusions']=fuse(frames)
    goal=np.asarray(o['goal']);n=np.asarray(o['endpoint']['front_normal'])
    R=orientation(np.arctan2(n[1],n[0]),90)
    R,r['bearing']=bearing(s,goal,R)
    if (pose(s)[:,:2]*R[:,:2]).sum()<0:R[:,:2]*=-1.
    a=goal-R[:,2]*.100
    b=goal-R[:,2]*.060
    seq,attempts=offset_plan(s,a,b,goal,R,pc)
    r.update(goal=goal,rotation=R,approach_trials=attempts)
    if seq is None:return dict(r,reason='no approach')
    selected=attempts[-1]
    r.update(sequence=seq,sweep=selected['sweep'],approach=selected['legs'])
    # Independent depth corroboration of the same measured upright position and width.
    r['agree']=[]
    from geometryK import search
    for frame in frames:
        candidates=[]
        for body in search(frame).get('objects',[]):
            for arc in body.get('samples',[]):
                if arc.get('ok') and abs(frame['table_z']+arc['h']*.001-goal[2])<=.005:
                    dist=np.linalg.norm(np.array(arc['center'])*.001-goal[:2])
                    candidates.append([float(dist),float(arc['radius'])])
        r['agree'].append(candidates)
    matches=[row[0][1]for row in r['agree']if len(row)==1 and row[0][0]<=.005]
    if r['sweep']['reason']!='clear':return dict(r,reason='wrist or palm')
    if any(q['reason']!='passes local geometry' for q in r['approach']):return dict(r,reason='approach')
    if len(matches)<2 or max(matches)-min(matches)>2.5:return dict(r,reason='no source confirmation')
    v=frames[0]
    evidence=route(v,pc,o,R)
    selected=feasible(evidence)
    rec=r
    rec['load']=evidence
    if selected is None:return dict(rec,reason='no carrier')
    rec['back']=selected['back']
    for stage,point in enumerate(seq[:-1]):
        best=1e6;stall=0
        for t in range((92,32,44)[stage]):
            diff=point-s['hand'];d=np.linalg.norm(diff)
            rv=Rotation.from_matrix(R@pose(s).T).as_rotvec()
            theta=np.linalg.norm(rv)
            if s['opening']<.93 or np.linalg.norm(v['base']-s['base'])>.012:return dict(rec,reason='pose')
            if theta<.045 and d<.005:break
            score=d+.15*theta
            if score<best-.001:best=score;stall=0
            else:stall+=1
            if stall>=10:return dict(rec,reason='stalled')
            M=rotation(s['quat']);dx=M.T@diff/max(.055,d/.48);ang=M.T@rv/max(.49,theta/.28)
            cmd={'action.end_effector_position':dx,'action.end_effector_rotation':ang,'action.gripper_close':np.zeros(1),'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)}
            done,s=send(cmd,'pregrasp %d'%stage)
            if done:return dict(rec,reason='native end')
        else:return dict(rec,reason='timeout')
    return serve(rec,v,s,R,selected['path'],float(np.median(matches))*.001,send,pc)

from carryingK import route

def feasible(d):
    if 'withdraw'not in d or any(e['reason']!='passes local geometry'for e in d['withdraw']):return None
    if d['gap']<.015 or not(.012<d['radius']<.068 and .095<d['height']<.37): return None
    if d['height']<2.5*d['radius'] or d['n']<150:return None
    def clear(q):return len(q['results'])==6 and all(n==0 and mx is not None and mx>0 and g['reason']=='passes local geometry' for (n,mx),g in q['results'])
    good=[q for q in d['checks']if clear(q)]
    if not good:return None
    return max(good,key=lambda q:(min(v[0][1]for v in q['results']),-q['back']))

def serve(rec,v,s,R,path,radius,send,pc=None):
    class Halt(Exception):pass
    names=rec['servo']=[]
    previous=None
    def phase(target,name,limit,tol,ang,close=False,hold=0,gripping=False):
        nonlocal s,previous
        best=1e6;stall=0
        detail=dict(name=name,target=target)
        names.append(detail)
        for i in range(limit+1):
            delta=target-s['hand'];d=np.linalg.norm(delta)
            rv=Rotation.from_matrix(R@pose(s).T).as_rotvec();theta=np.linalg.norm(rv)
            measured=float(.08*s['opening'])
            detail.update(index=i,d=d,angle=theta,width=measured)
            if np.linalg.norm(v['base']-s['base'])>.012 or np.linalg.norm(rotation(v['quat'])-rotation(s['quat']))>.035:raise Halt('base drift')
            if gripping and not max(.006,radius*1.1)<measured<min(.075,radius*2.9):raise Halt('purchase unconfirmed')
            if not close and not hold and measured<.0744:raise Halt('opening')
            if theta<ang and d<tol and i>=hold:return
            if i==limit:raise Halt('unreached')
            score=d+.15*theta
            if score<best-.00045:best=score;stall=0
            elif i>=hold:stall+=1
            if stall>=10:raise Halt('stalled')
            velocity=np.zeros(3) if previous is None else s['hand']-previous
            if np.linalg.norm(velocity)>.030:raise Halt('uncertain speed')
            previous=s['hand'].copy()
            damped=.90*delta-1.50*velocity
            M=rotation(s['quat']);dx=M.T@damped/max(.052,np.linalg.norm(damped)/(.72 if name in ('ascend','transit')else .31));angcmd=M.T@rv/max(.47,theta/.24)
            cmd={'action.end_effector_position':dx,'action.end_effector_rotation':angcmd,'action.gripper_close':np.array([float(close)]),'action.control_mode':np.zeros(1),'action.base_motion':np.zeros(4)}
            done,s=send(cmd,name)
            if done:raise Halt('native end')
    try:
        source,raised,retreated,high,portal,entry,landing=path
        phase(source,'approach neck',36,.003,.025)
        phase(source,'pinch',23,.004,.03,True,14)
        for t,n,k in ((raised,'lift',30),(retreated,'back',21),(high,'ascend',94),(portal,'transit',90),(entry,'insert',67),(landing,'land',24)):
            phase(t,n,k,.0018 if n in ('portal','transit','insert','land')else .003,.012 if n in ('transit','insert','land')else .029,True,gripping=True)
        phase(landing,'release',21,.003,.025,False,14)
        phase(entry,'clear',18,.003,.025)
        phase(portal,'withdraw',67,.004,.033)
        if pc is not None:
            plan=departure(s,pc,R,portal,entry,rec['load']['radius'])
            rec['departure']=plan
            if plan['reason']!='clear':return dict(rec,reason='unverified departure')
            phase(plan['target'],'step back',67,.004,.033)
        return dict(rec,reason='released')
    except Halt as e:return dict(rec,reason=str(e))

def offset_plan(s,a,b,goal,R,pc):
    forward=rotation(s['quat'])[:,0]
    right=np.array([forward[1],-forward[0],0.])
    trials=[]
    for deg in (90.,-90.,45.,-45.,0.):
        d=np.deg2rad(deg)
        shift=.080*(np.array([0.,0.,1.])*np.cos(d)+right*np.sin(d))
        seq=[a+shift,b+shift,b,goal]
        legs=[open_clear(pc,x,y,R)for x,y in zip(seq,seq[1:])]
        sweep=visible_sweep(s,seq[0],R,pc)
        trials.append(dict(offset_deg=deg,legs=legs,sweep=sweep))
        if sweep['reason']=='clear' and all(q['reason']=='passes local geometry'for q in legs):
            return seq,trials
    return None,trials

def bearing(s,goal,R):
    # Nominal Panda XML: right_hand .1065 m + gripper to EEF .097 m.
    # This order heuristic has no role in authorizing motion or overriding gates.
    shoulder=s['base']+rotation(s['quat'])[:,2]*.333
    candidates=[]
    for deg in (0.,15.,-15.,30.,-30.):
        Q=Rotation.from_euler('z',deg,degrees=True).as_matrix()@R
        dist=np.linalg.norm(goal-.2035*Q[:,2]-shoulder)
        candidates.append((dist,deg,Q))
    _,deg,q=max(candidates,key=lambda c:c[0])
    return q,dict(chosen=deg,distances=[[b,a]for a,b,_ in candidates])

def departure(s,pc,R,portal,entry,radius):
    diff=entry-portal
    length=np.linalg.norm(diff)
    if not .04<length<.30 or not .012<radius<.068:return dict(reason='distance')
    axis=diff/length
    Q=pose(s)
    error=Rotation.from_matrix(R@Q.T).magnitude()
    if abs(axis[2])>1.e-6 or error>=.033 or s['opening']<.93:return dict(reason='pose')
    target=entry-.30*axis
    p=s['hand']
    if (p-target)@axis<=0:return dict(reason='reversed')
    sweep=visible_sweep(s,target,R,pc)
    hand=open_clear(pc,p,target,R)
    info=dict(target=target,start=p,axis=axis,sweep=sweep,hand=hand,gaps=[])
    if sweep['reason']!='clear'or hand['reason']!='passes local geometry':return dict(info,reason='approach blocked')
    for mesh in screen.__globals__['vertices']():
        extent=np.linalg.norm(mesh,axis=1).max()
        gap=min(np.min((entry-pt-mesh@R.T)@axis)for pt in (p,target))-radius
        info['gaps'].append(gap)
        if gap<.005+.033*extent:return dict(info,reason='placement clearance')
    return dict(info,reason='clear')
