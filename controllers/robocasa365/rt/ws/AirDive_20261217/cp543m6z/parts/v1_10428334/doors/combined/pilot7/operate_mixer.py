"""A bounded reveal for tall countertop appliances, using only task text, native RGB-D and hand feedback."""
from depth import cloud,rotation,hand
import numpy as np
def inspect_opening(v,r,project_tool=False):
    pc=cloud(v).reshape(-1,3)
    x,y,z=pc.T
    m=(abs(y)<.48)&(x>.18)&(x<.66)&(z>.83)&(z<1.02)
    h,bins=np.histogram(z[m],bins=np.arange(.83,1.024,.005))
    if h.max()<450:return False
    surface=float(np.median(z[m&(abs(z-bins[np.argmax(h)])<.006)]))
    upright=(x>.14)&(x<.56)&(np.abs(y)<.24)&(z>surface+.14)&(z<surface+.347)
    roof=(x>.134)&(x<.42)&(np.abs(y)<.24)&(z>surface+.27)&(z<surface+.345)
    path=(x>.02)&(x<.30)&(y<-.114)&(y>-.405)&(z>1.275)&(z<1.462)
    lane=(x>.012)&(x<.239)&(y<-.105)&(y>-.405)&(z>1.266)&(z<1.453)
    if project_tool:
        # A portion of the gripper housing can occlude the appliance. Mask
        # only the surface of the physical palm, in its observed tool pose.
        from scipy.spatial import ConvexHull
        from scipy.spatial.transform import Rotation as Rot
        import roll
        inside=path|lane
        M=(Rot.from_quat(v['rot'])*Rot.from_euler('z',-np.pi/2)).as_matrix()
        eq=ConvexHull(roll.tool()[0]).equations
        own=np.zeros(len(pc),dtype=bool)
        points=(pc[inside]-hand(v))@M
        if len(points)>200:return False
        if len(points):
            d=(points@eq[:,:3].T+eq[:,3]).max(1)
            own[inside]=(d<=.0006)&(d>=-.004)
        path&=~own;lane&=~own
        r['projected_tool_pixels']=int(own.sum())
    hand0=hand(v); gap=float(hand0[2]-np.max(z[roof])) if roof.any() else -1.
    r.update(surface=surface,top=int(roof.sum()),tall=int(upright.sum()),lateral=int(path.sum()),above=gap)
    if not .20<hand0[0]<.31 or abs(hand0[1])>.08 or not 1.26<hand0[2]<1.398:return False
    if r['tall']<=340:return False
    if r['top']<=180:
        if not project_tool or r['top']<110 or r['tall']<500 or r['lateral'] or lane.any():return False
        s=pc[roof]
        ext=np.ptp(s,axis=0)
        n=len(np.unique(np.floor(s[:,2]/.005)))
        if not (.024<ext[0]<.17 and .072<ext[1]<.235 and .033<ext[2]<.085 and n>=7):return False
        r['narrow_roof']=dict(visible=ext,levels=n)
    if hand0[2]<=1.275 or gap<=.031:
        from scipy.spatial.transform import Rotation as Rot
        import roll
        # The first command is a vertical raise. Require the whole visible
        # housing to remain strictly below both closing finger envelopes.
        if not (.018<gap and r['lateral']==0 and .1<v['opening']<.85):return False
        U=(Rot.from_quat(v['rot'])*Rot.from_euler('z',-np.pi/2)).as_matrix()
        if U[2,2]>-.94:return False
        H,F=roll.tool()
        def envelope(vertices):
            result=[]
            for part in np.split(vertices,2):
                direction=np.sign(part[:,0].mean())
                extra=np.r_[direction*v['opening']*.04,0.,0.]
                result.extend([part,part+extra])
            return np.vstack(result)
        V=np.vstack([H,envelope(F)])@U.T+hand0
        inner=np.min(V,0)[:2]-.016
        outer=np.max(V,0)[:2]+.016
        appliance=(x>.135)&(x<.57)&(abs(y)<.34)&(z>surface+.15)&(z<hand0[2]-.012)
        if not appliance.any():return False
        clearance=float(V[:,2].min()-z[appliance].max())
        near=appliance&np.all((pc[:,:2]>inner)&(pc[:,:2]<outer),axis=1)
        r.update(raise_under=int(near.sum()),raise_margin=clearance)
        raised=V+np.r_[0.,0.,1.382-hand0[2]]
        measured=roll.separation(pc[appliance],np.vstack((V,raised)))
        r['raise_swept']=measured
        if clearance<.008 or measured<.012:return False
    if r['lateral']==0:return True
    # A tall appliance can block the first lateral move. Recheck the actual
    # shorter sweep and retreat straight back first. Never move through a point.
    r['short_sweep']=int(lane.sum())
    return not lane.any()
def opening(v,r):
    if inspect_opening(v,r):return True
    before=dict(r)
    ok=inspect_opening(v,r,True)
    r['before_projection']=before
    return ok
def command(delta,power=0.,mode=False):
    delta=np.asarray(delta)
    return {'action.end_effector_position':delta/max(.053,np.linalg.norm(delta)),
       'action.end_effector_rotation':np.zeros(3),'action.gripper_close':np.ones(1),
       'action.base_motion':np.array([power,0.,0.,0.]),'action.control_mode':np.array([float(mode)])}
def observe(v,send,grab,r):
    if not opening(v,r):return None,'unsupported head or retreat'
    start=hand(v);s=v;r['retreat']=[]
    waypoints=[('raise',np.r_[start[:2],1.382],25,.020)]
    if r['lateral']:
        waypoints.extend([('clearance first',np.r_[.151,start[1],1.374],29,.015),
                          ('clear right',np.r_[.150,-.317,1.355],46,.019)])
    else:waypoints.append(('clear right',np.array([.198,-.317,1.355]),45,.024))
    for name,target,n,tol in waypoints:
        for i in range(n):
            delta=target-hand(s)
            if np.linalg.norm(delta)<tol:break
            done,s=send(command(delta),name)
            if done:return None,'native end'
            if hand(s)[2]<start[2]-.014 or np.linalg.norm((s['base']-v['base'])[:2])>.03:return None,'unsafe motion'
        r['retreat'].append(dict(stage=name,hand=hand(s)))
        if np.linalg.norm(target-hand(s))>tol+.005:return None,'unreached '+name
    p=hand(s)
    if not (p[1]<-.24 and 1.305<p[2]<1.394 and .13<p[0]<.26):return None,'arm not stowed'
    pc=cloud(v).reshape(-1,3)-p
    corridor=(pc[:,0]<.02)&(pc[:,0]>-.29)&(abs(pc[:,1])<.087)&(abs(pc[:,2])<.081)
    r['blocked']=int(corridor.sum())
    if r['blocked']>0:return None,'obstruction in departure'
    basis=rotation(v['quat']);b=v['base']
    distance=.207
    # Keep a distant appliance inside the same calibrated working volume.
    # Upper housing and supporting region must both be visibly set back.
    scene=cloud(v).reshape(-1,3)
    x,y,z=scene.T
    high=(x>.254)&(x<.501)&(abs(y)<.24)&(z>r['surface']+.236)&(z<r['surface']+.388)
    low=(x>.19)&(x<.49)&(abs(y)<.265)&(z>r['surface']+.100)&(z<r['surface']+.19)
    if high.sum()>240 and low.sum()>246:
        near=float(np.quantile(x[high],.09));support=float(np.quantile(x[low],.15))
        if near>.313 and support>.298 and abs(near-support)<.055:
            distance=float(np.clip(.457-near,.079,.183))
        r['range_observation']=[near,support]
    r['selected_distance']=distance
    shift=0;stop=0
    for j in range(52):
        if stop or shift>distance-.008:power=0.;stop+=1
        else:power=-float(np.clip((distance-shift)*10,.40,.72))
        done,s=send(command(np.zeros(3),power,True),'base retreat')
        if done:return None,'native end'
        drift=(s['base']-b)@basis;shift=-drift[0]
        r['shift']=drift
        if not -.015<shift<distance+.045 or np.linalg.norm(drift[1:])>.035 or np.linalg.norm(rotation(s['quat'])-basis)>.075:return None,'unconfirmed retreat'
        if np.linalg.norm(hand(s)-p)>.045 or (j>=9 and shift<.012):return None,'stance changed'
        if stop>=4:break
    if stop<4 or abs(shift-distance)>.032:return None,'short retreat'
    return grab('panel'),'reacquired'
def recenter(frame,send,grab,r):
    # One bounded correction to keep the housing inside the measured envelope.
    if r.get('obstacle',1)!=0:return None
    lateral=(.433<r.get('face',0)<.514 and .09<abs(r.get('mid',0))<.13
             and .223<r.get('tip',0)<.274 and r.get('raw_obstacle',1)==0)
    if not lateral and not .514<r.get('face',0)<.564:return None
    if not .238<r.get('span',0)<.343 or r['shift'][0]>-.165:return None
    dx=0. if lateral else float(np.clip(r['face']-.466,.0,.079))
    dy=float(np.clip(r['mid'],-.115,.115))if abs(r['mid'])>.09 else 0.
    return relocate(frame,send,grab,r,dx,dy)
def relocate(frame,send,grab,r,dx,dy):
    p=hand(frame);basis=rotation(frame['quat'])
    if not (.135<p[0]<.21 and 1.32<p[2]<1.39 and p[1]<-.26):return None
    q=cloud(frame).reshape(-1,3)
    x,y,z=q.T
    front=(x>.078)&(x<.173+dx)&(y>min(dy,0)-.332)&(y<max(dy,0)+.332)&(z>.64)&(z<1.11)
    arm=(x>.198)&(x<p[0]+dx+.073)&(y>p[1]+min(dy,0)-.08)&(y<p[1]+max(dy,0)+.08)&(z>1.247)&(z<1.495)
    log=r['recenter']=dict(dx=dx,dy=dy,base_obstructions=int(front.sum()),wrist_obstructions=int(arm.sum()))
    if front.any()or arm.any():return None
    s=frame;stop=0
    goal=np.r_[dx,dy,0.]
    history=[]
    for i in range(37):
        motion=(s['base']-frame['base'])@basis
        residual=goal-motion
        # At low drive the base comes to rest a few mm short.
        # The measured camera pose is used after four braking ticks.
        history.append(motion)
        quiet=i>=4 and np.linalg.norm(motion-history[-4])<.0015 and np.linalg.norm(residual)<.012
        if quiet and not stop:log['settled_early']=i
        if np.linalg.norm(residual)<.006 or stop or quiet:velocity=np.zeros(2);stop+=1
        else:velocity=residual[:2]/max(.056,np.linalg.norm(residual)/.522)
        cmd=command(np.zeros(3),mode=True)
        cmd['action.base_motion'][:2]=velocity
        terminal,s=send(cmd,'recenter')
        drift=(s['base']-frame['base'])@basis
        log.update(n=i+1,drift=drift)
        if terminal or np.linalg.norm(drift-goal)>.157 or np.linalg.norm(drift)>.155 or np.linalg.norm(hand(s)-p)>.036 or abs(drift[2])>.015 or np.linalg.norm(rotation(s['quat'])-basis)>.053:return None
        if stop>=4:break
    if stop<4 or np.linalg.norm(drift-goal)>.015:return None
    return grab('centered')
def run(instruction,v,send,grab,budget):
    if instruction.lower().strip(' .')!='open the stand mixer head':return dict(reason='instruction')
    r={}
    step_count=[0]
    raw=send
    def send(cmd,stage):
        step_count[0]+=1
        return raw(cmd,stage)
    f,r['reason']=observe(v,send,grab,r)
    if f is not None:
        from sensor import path
        from lift import operate
        b=path(f,r)
        if b is None:
            fresh=recenter(f,send,grab,r)
            if fresh is not None:
                initial=dict(r)
                r={'surface':r['surface'],'primary':initial}
                f=fresh
                b=path(f,r)
        if b is None:
            import arch
            c=arch.proposal(f,r)
            if c is not None and 'primary' not in r and -.072<r['direction']*c['target'][1]<.075:
                # Leave room for the end of the observed arch to turn back.
                side=r['direction']
                dy=side*float(np.clip(c['target'][1]*side-.115,-.115,-.04))
                fresh=relocate(f,send,grab,r,0.,dy)
                if fresh is None:return dict(r,reason='no clear lateral recenter')
                q=dict(primary=r,surface=r['surface'])
                path(fresh,q)
                updated=arch.proposal(fresh,q)
                if updated is None or q['direction']!=side:return dict(q,reason='lost arch')
                ref=(c['target']-r['recenter']['drift'])@rotation(f['quat']).T@rotation(fresh['quat'])
                q['preservation']=float(np.linalg.norm(updated['target']-ref))
                if q['preservation']>.015:return dict(q,reason='arch position changed')
                f,r,c=fresh,q,updated
            r['reason']='no free end' if c is None else arch.follow(f,c,send,r,grab)
        else:r['reason']=operate(f,b,send,r,lambda:budget-step_count[0])
    return r
