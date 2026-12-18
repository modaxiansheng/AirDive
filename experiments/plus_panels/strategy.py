"""Dispatch from one perturbed RGB-D stream and a task-independent command."""
from contextlib import contextmanager
from unittest.mock import patch
from dataclasses import replace
import re
import numpy as np
from airdive_v3 import compound,fixtures
from scripts import plus_carry as carry, plus_ground as ground, plus_rules as base
from . import footprint, insert, v4, exposure

# Strip virtual filenames in the public command. The controller never receives
# the suffix, the perturbation class, or the job index.
suffix=re.compile(r'\s+(?:view(?: \d+){5} initstate \d+(?: noise \d+)?|(?:light|add|table|tb) \d+|(?:moved )?level\d+ sample\d+)$')
def command(s):
    text=suffix.sub('', ' '.join(s.strip(' .').lower().split()))
    if not text:raise ValueError('empty instruction')
    return text

@contextmanager
def augment(text,events):
    plate,oven,boxes=fixtures.push_plate,compound._microwave,carry.detect
    def push(loc,s):
        n=s.env.steps
        with patch.object(v4,"ring",exposure.ring),patch.object(v4,"burner",exposure.burner):
            if v4.push(loc,s,events):return True
        assert n==s.env.steps
        return plate(loc,s)
    def close(loc,s):
        n=s.env.steps
        if insert.handle(loc,s,ground.normalize(text),events):return True
        assert n==s.env.steps
        return oven(loc,s)
    def detect(frame):
        old=boxes(frame)
        goals=carry.items(text)
        if not set(goals)&{'butter','cream cheese','chocolate pudding'}:return old
        return footprint.update(frame,old,goals,events)
    with patch.object(compound,'_microwave',close),patch.object(fixtures,'push_plate',push),patch.object(carry,'detect',detect):
        yield

def dispatch(obs,servo,route,events,pots=None):
    text=command(obs.instruction)
    obs=replace(obs,instruction=text)
    with augment(text,events):
        if base.groceries.items(text):
            y=obs.arms['right'].xyz[1]
            servo.move('right',np.array([-.315,y,obs.table_z+.29]),1.,0.,'uncover',limit=20,tolerance=.015)
        for name in base.evaluate.ranked(None):
            if servo.done:break
            route.append(name)
            before=servo.env.steps
            if base.evaluate.SKILLS[name].handle(obs,servo,text):return name,None
            if servo.env.steps>before:return None,'incomplete skill'
        if pots and not servo.done and not servo.env.steps and len(route)==4:
            if pots.handle(obs,servo,ground.normalize(text),events):return 'double pot',None
            assert servo.env.steps==0
        return None,'no applicable skill'
