from contextlib import contextmanager
from unittest.mock import patch
from airdive_v3 import evaluate as ev, fixtures
from . import follow

@contextmanager
def apply(active,record):
    if not active:
        yield
        return
    prior=fixtures.drawer
    def execute(obs,servo,text):
        intent=follow.intent(text)
        if intent and not servo.done and servo.env.steps==0:
            preview=isinstance(servo,ev.Preview)
            steps=servo.env.steps
            events=[]
            if not preview:record['drawer']=events
            with patch.object(fixtures,'drawer',prior):
                if follow.recover(obs,servo,text,events):
                    if preview or servo.env.steps<=steps:raise RuntimeError('unexpected drawer branch')
                    return True
            if events or steps!=servo.env.steps:raise RuntimeError('withdrawal after commit')
        return prior(obs,servo,text)
    with patch.object(fixtures,'drawer',execute):
        yield
