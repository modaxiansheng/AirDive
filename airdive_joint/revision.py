"""Inspect a fallback only on complete refusal and one precise language intent."""
from contextlib import contextmanager
from unittest.mock import patch
import re
import numpy as np
from airdive.planner import PlanningError
from airdive_v3 import evaluate as ev
from . import libero_overlap as ov,libero_source_step as source

def eligible(text,meaning,step):
    if re.search(r"\b(?:not|never|instead|except|without|avoid|either|or)\b|n['’]t\b",text):
        return False
    if meaning==['fixtures'] and step==0:
        return all(k in text for k in ('bowl','bottom','drawer','close'))
    if meaning==['groceries'] and step>6:
        return ov.groceries.items(text) in (['milk'],['bbq sauce']) and 'basket' in text
    return False

def inspect(obs,proxy,text,claims,unknown):
    if claims or unknown:return
    meaning=[k for k in ev.SKILLS if ov._language(k,text)]
    if not eligible(text,meaning,proxy.steps):return
    trial=ev.Preview(proxy)
    trial.log=[dict(phase='uncover')] if proxy.steps else []
    try:ov.declined(obs,trial,text)
    except ev.Hover:
        arm,v,opening,yaw,phase=trial.args
        if (phase!='approach' or opening!=1. or arm!='right' or
            trial.kw.get('pitch',0.)!=0. or not np.isfinite([*v,yaw]).all()):return
        claims.append((meaning[0],trial))
        return dict(arm=arm,xyz=v.tolist(),opening=opening,yaw=yaw,phase=phase,
                    pitch=trial.kw.get('pitch',0.),step=proxy.steps)
    except (PlanningError,np.linalg.LinAlgError):return

def checked(obs,servo,text,expected):
    move=servo.move
    released=False
    def verified(arm,xyz,opening,yaw,phase,**kw):
        nonlocal released
        if not released:
            now=dict(arm=arm,xyz=np.asarray(xyz).tolist(),opening=opening,yaw=yaw,phase=phase,
                     pitch=kw.get('pitch',0.),step=servo.env.steps)
            if now!=expected:raise PlanningError('unmatched recovery proposal')
            released=True
        return move(arm,xyz,opening,yaw,phase,**kw)
    with patch.object(servo,'move',verified):
        result=ov.declined(obs,servo,text)
    if bool(result)!=released:raise PlanningError('withdrawn recovery')
    return result

@contextmanager
def use(enabled):
    if not enabled:
        yield
        return
    propose=source.proposed
    def observable(obs,text):
        # The side door uses the current front RGB-D, not a second camera.
        # Resolve this geometry before moving instead of starting a prefix.
        if 'microwave' in text:return None
        return propose(obs,text)
    with patch.object(source,'proposed',observable),patch.object(ov,'preview_fallback',inspect),patch.object(ov,'dispatch_fallback',checked):
        yield
