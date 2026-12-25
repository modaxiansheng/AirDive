"""Caller owns a single simulator, camera validation, 20 Hz scheduling, model, score and audit."""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
from importlib import import_module
from unittest.mock import patch
from contextlib import ExitStack
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
PROVENANCE = json.loads((ROOT/'reference.json').read_bytes())
MUG = 'pick the mug from the counter and place it under the coffee machine dispenser'
BOARD = ('pick up the sponge from the counter and clean the cutting board by briefly '
         'scrubbing or pressing down on the cutting board. once finished, release the sponge')

def _verify(directory, hashes):
    directory = Path(directory).resolve()
    for name, expected in hashes.items():
        p = directory/name
        if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(directory):
            raise ValueError(f'missing or indirect {name}')
        if sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f'unverified module {name}')

_verify(ROOT/'board', PROVENANCE['board_copy'])
from .board import guardcam, side

def route(text):
    if not isinstance(text,str):
        return None
    sentence = ' '.join(text.casefold().split()).removesuffix('.')
    return {MUG:'mug',BOARD:'board'}.get(sentence)

def matches(text):
    return route(text) is not None

def snapshot(obs, env):
    """One already acquired image plus proprioception at the same step, with original array dtypes."""
    raw = env.raw
    right = env.proprio()['right']
    cam = obs.camera
    return dict(rgb=cam.rgb.copy(), depth=cam.depth.copy(), K=cam.K.copy(), T=cam.T.copy(),
                table_z=obs.table_z, hand=right.xyz.copy(), opening=right.opening,
                base=np.asarray(raw['state.base_position']).copy(),
                quat=np.asarray(raw['state.base_rotation']).copy(),
                arm=np.asarray(raw['state.end_effector_position_relative']).copy(),
                rot=np.asarray(raw['state.end_effector_rotation_relative']).copy())

class NativePort:
    """Bind the released right-hand target converter to send(raw_command, stage)."""
    def __init__(self,env,send):
        from airdive.api import Target
        from airdive_casa import adapter
        _verify(Path(adapter.__file__).resolve().parent,{'adapter.py':PROVENANCE['bundle']['src/airdive_casa/adapter.py']})
        self.env,self.send,self.adapter,self.Target=env,send,adapter,Target

    def __call__(self,cmd,stage):
        return self.send(cmd,stage)

    def target(self,xyz,yaw,opening,stage):
        e=self.env
        ctrl=e.robot.composite_controller
        mode=ctrl.part_controllers['right'].input_ref_frame
        if mode not in ('base','world'):
            raise ValueError('unrecognized right-hand frame')
        basis=ctrl.get_controller_base_pose('right')[1] if mode=='base' else None
        data=e.native.sim.data
        cmd=self.adapter.action(self.Target('right',xyz,opening,yaw),data.site_xpos[e.site],
                                data.site_xmat[e.site].reshape(3,3),basis)
        return self.send(cmd,stage)

def run(text,f,send,grab,budget):
    """H only. Pass a NativePort or equivalent object with .target and __call__.

    grab(name) returns a verified snapshot or None. Every dispatched action must
    return (terminal, proprioception). The initial snapshot must already have
    passed guardcam.check. The caller retains the per-step terminal check.
    """
    if route(text)!='board':
        raise ValueError('not a supported board instruction')
    if budget != 1200:
        raise ValueError('expected original 1200-step task horizon')
    if not callable(send) or not callable(getattr(send,'target',None)):
        raise TypeError('need raw and Cartesian command sinks')
    if not callable(grab):
        raise TypeError('missing verified camera callback')
    n=0
    ended=False
    seen=set()
    def issue(fn,*args):
        nonlocal n,ended
        if ended or n>=530:
            raise RuntimeError('no actions permitted after terminal')
        done,proprio=fn(*args)
        n+=1
        ended=bool(done or n>=530)
        return ended,proprio
    def raw(cmd,stage):
        if stage not in ('park','recenter') or cmd['action.gripper_close'].tolist()!=[0.]:
            raise ValueError('invalid mobile command')
        return issue(send,cmd,stage)
    def read(name):
        if ended or name not in ('parked','shifted') or name in seen:
            raise ValueError('unexpected read')
        seen.add(name)
        return grab(name)
    return side.run(text,f,lambda *args:issue(send.target,*args),raw,read)

def bind_mug(root):
    """Load verified controller modules in a fresh, single-episode worker only."""
    root=Path(root).resolve()
    bundle=root.parent/'pairs194'
    _verify(root,PROVENANCE['mug']['files'])
    _verify(bundle,PROVENANCE['bundle'])
    keys=('skill395','pose543','tray','extra543','preferred','retreat','translate','away')
    for key in keys:
        if key in sys.modules and Path(sys.modules[key].__file__).resolve()!=root/(key+'.py'):
            raise ValueError('contaminated module namespace '+key)
    sys.path.insert(0,str(root))
    modules={k:import_module(k) for k in keys}
    for k,x in modules.items():
        if Path(x.__file__).resolve()!=root/(k+'.py'):
            raise ValueError('controller path mismatch '+k)
    for key in ('airdive.control','airdive_casa.adapter','airdive.api','scripts.kitchen_retry'):
        if Path(import_module(key).__file__).resolve()!=bundle/'src'/(key.replace('.','/')+'.py'):
            raise ValueError('bundle mismatch '+key)
    from airdive.control import Servo
    return modules['skill395'],modules['pose543'],Servo

def run_mug(env,obs,planner,stack):
    """U only. Invoke after one native reset and the original model warm-up, no cache."""
    if route(obs.instruction)!='mug' or env.max_steps!=600 or env.steps!=0 or env.terminal:
        raise ValueError('wrong instruction, reset or horizon')
    skill,pose,Servo=stack
    detail={'version':'online-T-543U','code':PROVENANCE['mug']['files']['pose543.py']}
    with ExitStack() as edits:
        edits.enter_context(patch.object(Servo,'approach',pose.standback(Servo.approach,detail)))
        edits.enter_context(patch.object(Servo,'finish',pose.controller(Servo.finish,detail)))
        result=skill.rollout(env,obs,planner,'stream',1)
    result['shelf']=detail
    return result
