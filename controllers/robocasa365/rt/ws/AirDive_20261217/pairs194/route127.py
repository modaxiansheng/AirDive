"""One-process integration point. Keep the original dispatcher and gym result for all other instructions."""
from functools import partial
from unittest.mock import patch
from pathlib import Path
import hashlib
import numpy as np
import primary,bearing104
from scripts import kitchen_target
from scripts import fixture_routes,fixture_live
from scripts import cpu_kitchen

_reference=kitchen_target.rollout
_native_hash=kitchen_target.fingerprint

def eligible(text):
    return primary.side_for(text) is not None and kitchen_target.route(text)=='general'

def rollout(env,obs,planner,mode,max_plans,*,enabled=True,record=None):
    """Use in a single serial episode. record(kind,step,obs) may copy current observations for audit only."""
    if not enabled or not eligible(obs.instruction):
        return _reference(env,obs,planner,mode,max_plans)
    if mode!='stream' or max_plans!=1 or env.steps!=0:
        raise ValueError('require a fresh single-plan observation')
    seen=[];raw=env.observe
    def observe():
        step=env.steps
        if seen or step<=0:raise RuntimeError('unregistered additional view')
        frame=raw()
        hand=env.proprio()['right'];measured=frame.arms['right']
        if (frame.instruction!=obs.instruction or step!=env.steps or not np.array_equal(measured.xyz,hand.xyz)
                or measured.opening!=hand.opening):
            raise RuntimeError('unmatched feedback')
        if record is not None:record('view',step,frame)
        seen.append(step)
        return frame
    if record is not None:record('primary',0,obs)
    with patch.object(primary,'execute',partial(bearing104.execute,enabled=True)),patch.object(env,'observe',observe):
        result=primary.control(env,obs,planner)
    result['result']=env.result()
    result['reobserved_steps']=seen
    return result

def fingerprint():
    """Bind both the original implementation and every imported drawer dependency."""
    h=hashlib.sha256(bytes.fromhex(_native_hash()))
    root=Path(primary.__file__).resolve().parent
    files=[Path(__file__),Path(fixture_routes.__file__),Path(fixture_live.__file__),Path(cpu_kitchen.__file__)]
    files.extend(root/name for name in (
            'primary.py','policy.py','selection.py','camera_review.py','candidate59.py','excluded.py',
            'reveal.py','contact63.py','column66.py','rescue71.py','shift84.py','bearing104.py'))
    for f in files:h.update(f.name.encode()+b'\0'+f.read_bytes())
    return h.hexdigest()
