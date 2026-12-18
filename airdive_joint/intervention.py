"""Unscored hardening of the visibility guard. Keep frozen trial source unchanged."""
from collections import Counter
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch
import numpy as np
from airdive.api import Target
from airdive.planner import PlanningError
from . import libero_overlap as ov

@contextmanager
def checked_clearance(enabled,record):
    parent=ov.evaluate.Continuation
    inspect=ov.assess
    detector=ov.groceries.detect
    active=None
    packet=None
    seen=Counter()
    calls=0

    class Clearance(parent):
        def __init__(self,*a,**kw):
            nonlocal active
            super().__init__(*a,**kw)
            active=self
            self.deferred=None

        def move(self,arm,xyz,opening,yaw,phase,**kw):
            if not (enabled and phase=='uncover' and arm=='right' and opening==1. and
                    not self.done and self.env.steps==0 and kw['limit']>6):
                return super().move(arm,xyz,opening,yaw,phase,**kw)
            goal=Target(arm,np.asarray(xyz,dtype=float),float(opening),float(yaw))
            state=self.env.proprio()[arm]
            if not np.isfinite([*xyz,yaw,opening]).all() or np.linalg.norm(state.xyz-xyz)>.95:
                raise PlanningError('unreachable camera clearance')
            entry=dict(phase=phase,arm=arm,xyz=goal.xyz.tolist(),opening=opening,
                       yaw=float(yaw),pitch=0.,at_step=0,start_ms=(perf_counter()-self.start)*1e3)
            self.log.append(entry)
            for _ in range(6):
                before=self.env.steps
                self.done=self.env.step(goal)
                if self.env.steps!=before+1:
                    raise RuntimeError('clearance step accounting')
                state=self.env.proprio()[arm]
                error=float(np.linalg.norm(state.xyz-xyz))
                if self.done or error<=kw['tolerance']:
                    break
            entry.update(steps=self.env.steps,error_m=error,actual=state.xyz.tolist(),
                         aperture=float(state.opening),end_ms=(perf_counter()-self.start)*1e3)
            if not self.done and error>kw['tolerance']:
                self.deferred=(arm,xyz,opening,yaw,phase,dict(kw,limit=kw['limit']-self.env.steps))

        def resume(self):
            arm,xyz,opening,yaw,phase,kw=self.deferred
            self.deferred=None
            return super().move(arm,xyz,opening,yaw,phase,**kw)

    def observe(obs):
        nonlocal packet,calls
        calls+=1
        frequencies=Counter()
        describe=ov.groceries.describe
        def classify(*args,**kw):
            name=describe(*args,**kw)
            if name is not None:
                frequencies[name]+=1
            return name
        with patch.object(ov.groceries,"describe",classify):
            result=detector(obs)
        # The transfer fallback can add or replace entries after this function
        # returns. Preserve only evidence seen in the original colour pass.
        packet={k:dict(v) for k,v in result.items() if isinstance(v,dict)}
        seen.clear()
        seen.update(frequencies)
        return result

    def _usable(item,needs_height):
        try:
            xy=np.asarray(item['xy'],dtype=float)
            pixels=item['pixels']
            if xy.shape!=(2,) or not np.isfinite(xy).all() or not isinstance(pixels,(int,np.integer)) or pixels<100:
                return False
            if needs_height and (not isinstance(item['height'],(int,float,np.floating)) or not np.isfinite(item['height'])):
                return False
            return True
        except (KeyError,TypeError,ValueError,OverflowError):
            return False

    def assess(obs,env,text):
        nonlocal packet,calls
        if not enabled or active is None or active.env is not env or not active.deferred:
            return inspect(obs,env,text)
        names=ov.groceries.items(text)
        state=env.proprio()['right']
        probe=record['checkpoint']
        if not np.isfinite([*state.xyz,state.opening,obs.table_z]).all():
            raise PlanningError('nonfinite state at clearance checkpoint')
        probe.update(step=env.steps,above_table_m=float(state.xyz[2]-obs.table_z),opening=state.opening)
        if len(names)!=1 or state.opening<.8 or state.xyz[2]<obs.table_z+.195:
            probe['reason']='unsupported pose or instruction'
        else:
            packet=None
            seen.clear()
            calls=0
            with patch.object(ov.groceries,'detect',observe):
                direct,info=inspect(obs,env,text)
            probe['proposal']=direct
            if direct!='groceries' or not info['extra_view'] or not packet or not all(x in packet for x in [names[0],'basket']):
                probe['reason']='no unique package and basket'
            elif calls!=1 or any(seen[k]!=1 for k in (names[0],'basket')):
                probe['reason']='ambiguous or substituted detection'
            elif not all(_usable(packet[k],k==names[0]) for k in (names[0],'basket')):
                probe['reason']='incomplete geometry or pixel support'
            else:
                item=packet[names[0]]
                basket=packet['basket']
                distance=float(np.linalg.norm(item['xy']-state.xyz[:2]))
                gap=float(np.linalg.norm(basket['xy']-state.xyz[:2]))
                probe.update(item_gap_m=distance,basket_gap_m=gap,item_pixels=int(item['pixels']),
                             item_height_m=float(item['height']),basket_pixels=int(basket['pixels']))
                if distance>.095 and gap>.105 and .01<item['height']<.18:
                    active.deferred=None
                    probe.update(reason='verified',accepted=True)
                    return direct,info
                probe['reason']='hand clearance or object height'
        probe['accepted']=False
        active.resume()
        if active.done:
            raise PlanningError('ended while restoring view')
        return inspect(obs,env,text)

    with patch.object(ov.evaluate,'Continuation',Clearance),patch.object(ov,'assess',assess):
        yield
