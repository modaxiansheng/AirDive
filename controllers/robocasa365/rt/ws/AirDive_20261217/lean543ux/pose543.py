"""Use only the measured grip frame supplied by the action interface, never simulator state."""
import math
from time import perf_counter
from functools import partial
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from airdive.api import Target
from airdive.planner import PlanningError
from airdive_casa import adapter
from scripts.kitchen_retry import tilted_action
import tray
from tray import require, mm
import extra543, preferred

def limit(v,radius):
    return v * min(1., radius / max(float(np.linalg.norm(v)),1e-12))

def orientation(yaw,axis,pitch):
    c,s=np.cos(yaw),np.sin(yaw)
    return Rotation.from_rotvec(-pitch*axis).as_matrix() @ np.array([[-s,c,0.],[c,s,0.],[0.,0.,-1.]])

class Track:
    """Maintain one choice of the symmetric jaw pose, with a bounded SO(3) innovation."""
    def __init__(self,axis,pitch,log):
        self.axis=np.asarray(axis)
        self.pitch=pitch
        self.log=log
        self.reference=None
        self.integral=np.zeros(3)
        self.error=math.inf
        self.near=0

    def __call__(self,target,position,measured,basis):
        cmd=tilted_action(target,position,measured,basis,axis=self.axis,pitch=self.pitch)
        basis=np.eye(3) if basis is None else basis
        require(np.isfinite(measured).all() and np.isfinite(position).all(),'Invalid wrist measurement')
        require(np.allclose(basis.T@basis,np.eye(3),atol=1e-5),'Uncalibrated action frame')
        if self.reference is None:
            self.reference=orientation(target.yaw,self.axis,self.pitch)
            if np.sum(self.reference[:,:2]*measured[:,:2])<0:self.reference[:,:2]*=-1.
        correction=Rotation.from_matrix(self.reference@measured.T).as_rotvec()
        self.error=float(np.linalg.norm(correction))
        residual=target.xyz-position
        require(np.linalg.norm(residual)<.110,'High approach diverged')
        self.near=self.near+1 if self.error<.065 and np.linalg.norm(residual)<.005 else 0
        # No integral while the wrist is in free swing. Discharge each axis on sign reversal.
        if len(self.log)>=7 and np.linalg.norm(residual)<.045:
            self.integral=np.where(self.integral*residual<0.,0.,self.integral)
            self.integral=limit(self.integral+.13*residual,.018)
        else:self.integral*=0.
        dp=limit(1.25*residual+self.integral,.033)
        dr=limit(correction,.40)
        cmd["action.end_effector_position"]=basis.T@dp/.05
        cmd["action.end_effector_rotation"]=basis.T@dr/.5
        self.log.append(dict(xyz=position.tolist(),rotation=measured.tolist(),basis=basis.tolist(),
                             delta_xyz=residual.tolist(),delta_rotation=correction.tolist(),
                             i_term=self.integral.tolist(),angle_rad=self.error,goal_rot=self.reference.tolist()))
        return cmd

def align(servo,arm,xyz,yaw,driver):
    """At most the original 36 ticks; use previously measured frames for the angular gate."""
    env=servo.env
    goal=Target(arm,np.asarray(xyz),1.,float(yaw))
    start=env.steps
    rec=dict(phase='align',arm=arm,xyz=goal.xyz.tolist(),opening=1.,yaw=goal.yaw,at_step=start,
             start_ms=(perf_counter()-servo.start)*1000)
    servo.log.append(rec)
    with patch.object(adapter,'action',driver):
        for i in range(36):
            if env.steps>=env.max_steps:
                servo.done=True
                break
            before=env.steps
            servo.done=env.step(goal)
            assert env.steps==before+1
            state=env.proprio()[arm]
            if servo.done or (i+1>=14 and driver.near>=2 and np.linalg.norm(state.xyz-goal.xyz)<=.0025):
                break
    state=env.proprio()[arm]
    rec.update(steps=env.steps-start,error_m=float(np.linalg.norm(state.xyz-goal.xyz)),
               actual=state.xyz.tolist(),aperture=float(state.opening),end_ms=(perf_counter()-servo.start)*1000)

def find_path(obs,c,source,log):
    draft={}
    try:
        result=preferred.plan(obs,c,source,draft)
        log.update(draft,path='low_tilt')
        return result
    except PlanningError as e:
        if str(e)!='No tray route with measured clearance':raise
        log['lower_attempts']=draft.get('approaches',[])

    try:
        result=tray.plan(obs,c,source,log)
        log['path']='unchanged'
        return result
    except PlanningError as e:
        if str(e)!='No tray route with measured clearance':raise
        log['path']='alternate'
        log['initial_attempts']=log.pop('approaches')
    try:
        return extra543.plan(obs,c,source,log)
    except PlanningError as e:
        if str(e)!='No tray route with measured clearance':raise
        log['prior_alternate']=log.pop('approaches')
    log['path']='diagonal'
    return preferred.diagonal(obs,c,source,log)

class Lower:
    def __init__(self,original,log):
        self.original=original
        self.log=log
        self.memory=None

    def __call__(self,target,position,measured,basis):
        cmd=self.original(target,position,measured,basis)
        require(np.all(np.isfinite(position)) and np.all(np.isfinite(measured)),'Lower state invalid')
        A=np.eye(3) if basis is None else basis
        require(np.allclose(A.T@A,np.eye(3),atol=1e-5),'Invalid lower frame')
        residual=target.xyz-position
        velocity=np.zeros(3)if self.memory is None else position-self.memory
        self.memory=position.copy()
        require(np.linalg.norm(velocity)<.030,'Uncertain descent velocity')
        require(residual[2]<=.006 and (residual[2]<-.020 or np.linalg.norm(residual[:2])<.010),'Descent moved past tracking range')
        dp=.90*residual-1.5*velocity
        dp[2]=np.clip(.72*residual[2]-1.5*velocity[2],-.024,.012)
        dp=limit(dp,.026)
        cmd['action.end_effector_position']=A.T@dp/.05
        self.log.append(dict(residual=residual.tolist(),velocity=velocity.tolist(),delta=dp.tolist()))
        return cmd

def controller(fallback,log):
    def finish(self,obs,proposal,approach):
        text=obs.instruction.lower()
        if proposal.action!='pick' or not all(t in text for t in ('mug','under','coffee','dispenser')):
            log['branch']='unmodified'
            return fallback(self,obs,proposal,approach)
        arm,c,_=approach
        require(arm=='right','Unsupported arm')
        log.update(branch='supported',source=list(proposal.source),destination_hint=list(proposal.destination))
        t=perf_counter()
        try:coords,yaw,pitch,axis=find_path(obs,c,proposal.source,log)
        finally:log['compute_ms']=(perf_counter()-t)*1000
        log.update(yaw=float(yaw),pitch=float(pitch),axis=axis.tolist(),checkpoints=[],servo=[])
        import retreat
        log['mobile']={'pitch_rad':float(pitch)}
        retreat.move(self,obs,c,coords,log['mobile'])
        if self.done:return
        driver=Track(axis,pitch,log['servo'])
        align(self,arm,coords[0],yaw,driver)
        def verify(n,phase):
            a=self.env.proprio()[arm]
            e=float(np.linalg.norm(a.xyz-coords[n]))
            log['checkpoints'].append(dict(phase=phase,error_mm=mm(e),opening=float(a.opening)))
            if self.done:return False
            require(e<.005,'Tracking uncertainty at '+phase)
            if phase=='align':require(driver.near>=2,'Wrist angle uncertain at align')
            if phase=='lift':require(.09<a.opening<.80,'Unverified hold after lift')
            if phase in ('transport','insert','place'):require(.065<a.opening<.80,'Hold indication lost at '+phase)
            return True
        if not verify(0,'align'):return
        action=partial(tilted_action,axis=axis,pitch=pitch)
        with patch.object(adapter,'action',action):
            for n,phase,opening,dwell in [(1,'lower',1.,0),(1,'grasp',0.,12),
                 (2,'lift',0.,0),(3,'transport',0.,0),(4,'insert',0.,0),(5,'place',0.,0),
                 (5,'release',1.,12),(6,'clear rim',1.,0),(7,'retract',1.,0)]:
                if self.done:return
                if phase=='release' and log['path']=='diagonal':
                    with patch.object(adapter,'action',Brake(action,log.setdefault('release_trace',[]))):
                        self.move(arm,coords[n],opening,yaw,phase,dwell=dwell,tolerance=.0025)
                elif phase=='lower' and pitch>np.deg2rad(30.):
                    with patch.object(adapter,'action',Lower(action,log.setdefault('lower_trace',[]))):
                        self.move(arm,coords[n],opening,yaw,phase,dwell=dwell,tolerance=.0025)
                else:self.move(arm,coords[n],opening,yaw,phase,dwell=dwell,tolerance=.0025)
                if not verify(n,phase):return
            if not self.done:
                import away
                away.move(self,obs,log,coords)
    return finish

def standback(fallback,log):
    """Move the staging point only when the vertical tool would overlap measured obstacles."""
    def approach(self,obs,action,src):
        if action!='pick' or not all(t in obs.instruction.lower() for t in ('mug','under','coffee','dispenser')):
            return fallback(self,obs,action,src)
        from airdive.geometry import contact,choose_arm
        import retreat
        c=contact(obs,src)
        high=max(c.top+.095,obs.table_z+.17)
        nominal=np.array([*c.xyz[:2],high])
        cloud,v=retreat.crop(obs.camera,(0,0,1000,1000))
        pc=cloud[v]
        before=retreat.corridor(pc,nominal,nominal)
        if before>=0:return fallback(self,obs,action,src)
        d={};forward=tray.perceive(obs,c,src,d)[5]
        offset=nominal-np.r_[forward*.020,0.]
        after=retreat.corridor(pc,offset,offset)
        log['standback']=dict(nominal=nominal.tolist(),target=offset.tolist(),prior_mm=mm(before),next_mm=mm(after))
        require(after>=.008,'Insufficient observed staging clearance')
        arm=choose_arm(obs,c.xyz)
        require(arm=='right','Unsupported arm')
        state=self.env.proprio()[arm]
        if state.xyz[2]<high-.04:
            self.move(arm,np.r_[state.xyz[:2],high],1.,c.yaw,'clear')
        self.move(arm,offset,1.,c.yaw,'approach')
        return arm,c,high
    return approach

class Brake:
    """Hold the tool in place through release with position-only damping."""
    def __init__(self, action,log):
        self.action=action
        self.log=log
        self.last=None
        self.total=np.zeros(3)
    def __call__(self,target,position,measured,basis):
        cmd=self.action(target,position,measured,basis)
        A=np.eye(3) if basis is None else basis
        require(np.all(np.isfinite(position)) and np.all(np.isfinite(measured)) and np.allclose(A.T@A,np.eye(3),atol=1.e-5),'Invalid release measurement')
        error=target.xyz-position
        speed=np.zeros(3)if self.last is None else position-self.last
        require(np.linalg.norm(error)<.010 and np.linalg.norm(speed)<.030,'Release drift')
        self.last=position.copy()
        self.total=np.where(self.total*error<0.,0.,self.total)
        self.total=limit(self.total+.35*error,.010)
        delta=limit(1.8*error-3.*speed+self.total,.025)
        cmd['action.end_effector_position']=A.T@delta/.05
        self.log.append(dict(diff=error.tolist(),speed=speed.tolist(),delta=delta.tolist()))
        return cmd
