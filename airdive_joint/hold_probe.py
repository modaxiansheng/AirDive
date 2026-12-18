"""Hold admission only. The original episode, model, servo and 20 Hz clock remain in control."""
from concurrent.futures import wait
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch
from .hold_recheck import before_repeat, PERIOD

def require(ok, why):
    if not ok:raise RuntimeError(why)

class Poll:
    """The same submitted Future supplies every query and both original result() calls."""
    def __init__(self, future, origin, report, *, now=perf_counter, block=wait):
        self.future=future
        self.origin=origin
        self.now=now
        self.block=block
        self.report=report
        self.holds=0
        self.servo=None
        self.clock=None
    def ms(self, t=None):
        return 1000*((self.now() if t is None else t)-self.origin)
    def done(self):
        p=self
        old=self.holds
        servo=self.servo
        terminal=bool(servo and servo.done)
        eligible=bool(old and not terminal and servo.env.steps==old)
        event=dict(holds=old,terminal=terminal,eligible=eligible,queries=[],wait=None)
        self.report['polls'].append(event)
        class Read:
            def done(self):
                begin=p.ms()
                value=p.future.done()
                event['queries'].append([begin,p.ms(),value])
                return value
            def exception(self):
                return p.future.exception()
        def pause(view,budget):
            start=p.ms()
            p.block((p.future,),timeout=budget)
            event['wait']=[start,p.ms(),1000*budget]
        reading=Read()
        initial=reading.done()
        if self.report['enabled'] and eligible and not initial:
            # Reuse the first read. Never make an extra availability query
            # unless the existing neutral prefix is actually pending.
            class Initial:
                first=True
                def done(self):
                    if self.first:
                        self.first=False
                        return initial
                    return reading.done()
                def exception(self):return reading.exception()
            check=before_repeat(Initial(),last=self.clock.last,holds=old,steps=servo.env.steps,
                                now=self.now,await_one=pause)
            event.update(cutoff=self.ms(check.cutoff),due=self.ms(check.due),reason=check.reason,
                         checked=self.ms(check.at))
            # A missed cycle stays visible. Fall through to the exact original
            # single hold; never catch up, cancel an issued action or skip ahead.
            ready=check.action=='rank'
        else:
            ready=initial
            event['reason']='original'
        event.update(chosen=ready,end=self.ms())
        return ready
    def commit(self,servo,original):
        e=self.report['polls'][-1]
        require(not servo.done and not e['chosen']and not e['terminal']and
                e['holds']==self.holds and 'commit'not in e, 'late or repeated hold')
        clock=servo.env._env.step.__self__
        require(clock.start==self.origin and clock.period==PERIOD and
              (self.clock is None or (self.clock is clock and self.servo is servo)), 'different clock')
        self.clock,self.servo=clock,servo
        e['commit']=self.ms()
        result=original(servo)
        e['native']=self.ms(clock.last)
        e['step']=servo.env.steps
        e['return']=self.ms()
        self.holds+=1
        return result
    def result(self):
        start=self.ms()
        z=self.future.result()
        self.report['joins'].append([start,self.ms()])
        return z

@contextmanager
def observe(ov,record,enabled):
    require(type(enabled)is bool and 'hold_clock'not in record,'intervention flag')
    report=record['hold_clock']=dict(enabled=enabled,polls=[],joins=[],submitted=0)
    executor,send=ov.ThreadPoolExecutor,ov._hold
    link=None
    class Executor(executor):
        def submit(self,fn,*args,**kw):
            nonlocal link
            require(link is None and fn is ov._predict and len(args)==3 and not kw,'extra request')
            future=super().submit(fn,*args,**kw)
            link=Poll(future,args[-1],report)
            report['submitted']+=1
            return link
    def hold(servo):
        require(link is not None,'no outstanding request')
        return link.commit(servo,send)
    with patch.object(ov,'ThreadPoolExecutor',Executor),patch.object(ov,'_hold',hold):
        yield
    require(link is not None and link.future.done()and report['joins'],'not joined')


def episode(job, planner, *, enabled):
    """Use one simulation thread and the paced Joint runner. No drawer reuse."""
    from . import libero_overlap, runner

    trace = {}
    with observe(libero_overlap, trace, enabled):
        row = runner.episode(job, planner, "joint", audit_request=True)
    return {**row, **trace}
