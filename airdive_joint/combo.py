"""Install the corrections only on their corresponding skill dispatch."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import numpy as np
from airdive_v3 import evaluate as ev, fixtures, compound, groceries
from . import insert, drawer, v4, repair

@contextmanager
def changes(active,events):
    if not active:
        yield
        return
    old_plate,old_fixture,old_cab=fixtures.push_plate,fixtures.handle,compound._microwave
    def plate(obs,servo):
        events.append(dict(test='slide'))
        before=servo.env.steps
        if v4.push(obs,servo,events):return True
        assert servo.env.steps==before
        return old_plate(obs,servo)
    def cabinet(obs,servo):
        events.append(dict(test='insert'))
        before=servo.env.steps
        if insert.handle(obs,servo,obs.instruction.lower(),events):return True
        assert servo.env.steps==before
        return old_cab(obs,servo)
    def fixture(obs,servo,text):
        if not all(x in text for x in ('bottom','drawer','bowl')):return old_fixture(obs,servo,text)
        events.append(dict(test='rim'))
        with patch.object(fixtures,'handle',old_fixture):
            return drawer.handle(obs,servo,text,events)
    with patch.object(fixtures,'push_plate',plate),patch.object(fixtures,'handle',fixture),patch.object(compound,'_microwave',cabinet):
        yield
def execute(obs,servo,active,events,route):
    text=obs.instruction.lower()
    with changes(active,events):
        if groceries.items(text):
            servo.move('right',np.r_[-.315,obs.arms['right'].xyz[1],obs.table_z+.29],1.,0.,'uncover',limit=20,tolerance=.015)
        for name,skill in ev.SKILLS.items():
            if servo.done:return None,'exhausted'
            route.append(name)
            before=servo.env.steps
            if skill.handle(obs,servo,text):return name,None
            if before!=servo.env.steps:return None,'incomplete skill'
        if active and not servo.done:
            events.append(dict(test='fallback'))
            if repair.handle(obs,servo,text):return 'repair',None
        return None,'no applicable skill'
