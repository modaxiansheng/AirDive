"""The two corrective steps on a running World. Every command goes through World.step and counts.
look(w):    uncover, one overhead picture, target rule of the last study, gripper to 10 cm above the target (vla_main/run/look.py, same moves, limits and tolerances).
restart(w): open the gripper, lift, back to the usual start pose of the arm. No picture, no localisation, only the arm's own state.
Both return a record; the caller then starts the policy afresh (new 'episode' or call 0)."""
import hashlib,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
_X=Path(__file__).resolve().parent/'xfer'
for _l in (_X/'code.sha256').read_text().splitlines():
    _h,_f=_l.split('  ');assert hashlib.sha256((_X/_f).read_bytes()).hexdigest()==_h,_f       # localiser and servo: unchanged files of the last study
from airdive.adapters import libero
from airdive.planner import PlanningError
from airdive_v3 import view,evaluate,groceries
import skill,rim,sensor
ABOVE,TRAVEL=.10,.29            # as in the last study: 10 cm above the target's highest surface; the arm crosses the scene 29 cm over the table

class Door:
    """What the adapter of the last study calls its simulator."""
    def __init__(self,w):self.w=w
    def __getattr__(self,k):return getattr(self.w.env,k)
    def step(self,a):self.w.step(a);return self.w.raw,0.,self.w.success,{}
class Bridge(libero.Libero):
    """The last study's adapter on the running World (no reset, no second simulator). variant 'pro' = pictures are rendered on demand, 384 x 384, clean RGB-D."""
    def __init__(self,w):
        self.variant='pro';self.resolution=384;self.max_steps=w.limit;self._env=Door(w);self._instruction=w.instruction
        self._wrapped_images=False;self._table=None;self._success=False;self.steps=w.steps;self._raw=libero._sensors(w.raw,False)
    def close(self):pass

def target(top,origin):
    """Target position (x, y, highest surface) by the rule of the last study; None if the picture gives none."""
    text=' '.join(top.instruction.strip(' .').lower().split())
    if 'bowl' in text:
        bank=rim.library(top,origin);src=bank['source']
        return (None if src is None else np.array(src,dtype=float)),dict(kind='plate',rims=len(bank['rims']))
    name=groceries.items(text)[0];rec,_=skill.library(top,name,'basket',None);p=rec['plans']['K']
    d=dict(kind='basket',name=name,candidates=len(rec['bank']),assign=rec['assign_first']['K'],uncertain=p['uncertain'])
    return (None if p['pick'] is None else np.r_[p['pick'],top.table_z+p['height']]),d

def look(w,save=None):
    """Without a target the arm returns to its start position. save(top): gets the overhead picture (top.camera.rgb)."""
    t0=time.perf_counter();moves=[];first=w.steps;env=Bridge(w);obs=env.observe();origin=obs.arms['right'].xyz.copy();servo=evaluate.Continuation(env,t0,moves)
    rec=dict(step='look',found=False,error=None,table_z=obs.table_z,origin=origin.tolist())
    try:
        servo.move('right',np.r_[-.315,origin[1],obs.table_z+.29],1.,0.,'uncover',limit=20,tolerance=.015)
        top=view.overhead(env,obs);rec.update(shot_step=env.steps,image=sensor.image(top))
        if save:save(top)
        try:goal,info=target(top,origin);rec.update(info)
        except PlanningError:raise
        except Exception as ex:goal=None;rec['error']='localiser: '+repr(ex)[:300]
        if goal is None:
            servo.move('right',np.r_[origin[:2],max(origin[2],obs.table_z+TRAVEL)],1.,0.,'back',limit=40,tolerance=.02)
            servo.move('right',origin,1.,0.,'back to start',limit=20,tolerance=.01)
        else:
            z=goal[2]+ABOVE;rec.update(found=True,target=goal.tolist())
            servo.move('right',np.r_[goal[:2],max(z,obs.table_z+TRAVEL)],1.,0.,'over target',limit=40,tolerance=.02)
            servo.move('right',np.r_[goal[:2],z],1.,0.,'10 cm above',limit=20,tolerance=.01)
    except PlanningError as ex:rec['error']='move: '+str(ex)
    assert env.steps==w.steps
    rec.update(steps=w.steps-first,moves=moves,seconds=time.perf_counter()-t0,end=w.pose()[0].tolist());return rec

# Usual start pose of LIBERO's arm (grip site: position in m, rotation vector): forward kinematics of its nominal start joints, the same in all tasks of a suite.
# The median of the 500 official init states of the unperturbed tasks lies within 1.5 mm; those states scatter by about 1 cm (test.py nominal).
HOME={'libero_spatial':(-.20846,0.,1.17328,-2.19205,-2.19313,.06228),'libero_object':(-.14846,0.,.26128,-2.19205,-2.19313,.06228)}
CLEAR=.04                       # the hand crosses the scene 4 cm above the start pose (31 and 26+4 cm over the table), over the bowl on the cabinet too

# Elbow (joint 4) of the Panda: its longest reach is at -0.47 rad because of the elbow offsets. Beyond it a hand command that pulls back drives the elbow
# further to its stop at -0.07 and the arm is stuck. Near there the hand first goes on outwards until the elbow is through, then back towards the shoulder.
NEAR,THROUGH,STRETCHED,BENT=-.47,-.6,-1.,-1.3
def servo(w,xyz,R,phase,moves,limit,tol,turn=None):
    """Delta commands (5 cm and 0.5 rad per axis and step at most) towards one pose, gripper open. A stretched arm is bent first, hand orientation kept. Uses the arm's own joint angles only."""
    n=w.steps;mode=keep=None;bend=out=0;d=w.env.sim.data;foot=np.asarray(w.env.robots[0].base_pos)+[0,0,.333]
    for _ in range(limit):
        if w.done:break
        p,M=w.pose();turned=Rotation.from_matrix(R@M.T).as_rotvec();lift=phase=='lift'
        if (abs(xyz[2]-p[2]) if lift else np.linalg.norm(xyz-p))<=tol and (turn is None or np.linalg.norm(turned)<=turn):break
        q=w.joints()[3]
        if mode is None and q>STRETCHED:mode,keep='in',M
        if mode=='in' and q>NEAR and out<12:mode='out'
        if mode=='out' and (q<THROUGH or out>=12):mode='in'
        out=out+1 if mode=='out' else max(0,out-2)              # never outwards for long: after 12 commands at least 6 back
        if mode=='in' and q<BENT:mode=None
        if mode:
            u=foot-d.get_body_xpos('robot0_link6');v=.05*u/np.linalg.norm(u)*(-1 if mode=='out' else 1);turned=Rotation.from_matrix(keep@M.T).as_rotvec();bend+=1
        else:v=np.r_[0,0,xyz[2]-p[2]] if lift else xyz-p
        w.step(np.clip(np.r_[v/.05,turned/.5,-1.],-1,1))
    p,M=w.pose();moves.append(dict(phase=phase,xyz=np.round(xyz,4).tolist(),steps=w.steps-n,bend=bend,error_m=float(np.linalg.norm(xyz-p)),error_rad=float(np.linalg.norm(Rotation.from_matrix(R@M.T).as_rotvec()))))

def restart(w):
    """Open where the hand is (what it holds falls there), straight up, straight across, down to the usual start pose."""
    t0=time.perf_counter();first=w.steps;moves=[];h=np.asarray(HOME[w.suite]);home,R=h[:3],Rotation.from_rotvec(h[3:]).as_matrix();p,M=w.pose()
    rec=dict(step='restart',origin=p.tolist(),opening=w.opening())
    n=w.steps
    for i in range(12):                                  # at least 4 steps, then until the fingers are open
        if w.done or (i>=4 and w.opening()>.95):break
        w.step(np.r_[np.zeros(6),-1.])
    moves.append(dict(phase='open',steps=w.steps-n,opening=w.opening()))
    p=w.pose()[0];high=home[2]+CLEAR
    if p[2]<high-.02:servo(w,np.r_[p[:2],high],R,'lift',moves,40,.02)
    servo(w,np.r_[home[:2],max(high,p[2])],R,'across',moves,40,.02);servo(w,home,R,'home',moves,40,.005,.03)
    p,M=w.pose();rec.update(steps=w.steps-first,moves=moves,seconds=time.perf_counter()-t0,end=p.tolist(),error_m=float(np.linalg.norm(p-home)),error_rad=float(np.linalg.norm(Rotation.from_matrix(R@M.T).as_rotvec())),joint_shift=np.round(w.joints()-w.home_joints,4).tolist());return rec
