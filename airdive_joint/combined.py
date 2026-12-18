"""One policy for both suites. The skill layer receives only text, RGB-D and the servo."""
from contextlib import contextmanager
from unittest.mock import patch
import re
from airdive_v3 import fixtures
from . import libero_overlap as dispatch
from .intervention import checked_clearance
from . import combo,repair,bar1,packet1

@contextmanager
def integrated(enabled, record):
    if not enabled:
        yield
        return
    base=fixtures.handle
    events=record['events']
    def decline(obs,servo,text):
        if (servo.done or any(m['phase']!='uncover' for m in servo.log)
            or re.search(r"\b(?:not|never|instead|except|without|avoid|either|or)\b|n['’]t\b",text)):
            return None
        name=None
        start=servo.env.steps
        if repair.handle(obs,servo,text):
            name='geometry'
        elif not servo.log:
            assert start==servo.env.steps
            with patch.object(fixtures,'handle',base):
                if bar1.recover(obs,servo,text,events):
                    name='rails'
                else:
                    assert start==servo.env.steps
                    if packet1.recover(obs,servo,text,events):
                        name='packet'
        record['fallback']=dict(start=start,end=servo.env.steps,selected=name)
        assert name or start==servo.env.steps
        return name
    with (combo.changes(True,events), checked_clearance(True,record),
          patch.object(dispatch,'declined',decline)):
        yield
