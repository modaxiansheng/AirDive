"""One-trial bootstrap overlap. Intercept neither model prompts nor robot actions."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import threading,time,json
from unittest.mock import patch

CLOCK=time.perf_counter
def compatible(run):
    expected={'run.py':'8550277168a29cf086f18aa9f11a5535117d2c396f5ede6a62d1992da9fbf255',
        'qwen.py':'67777d3d4d5e20779a1812c2edb195834c121bea3524fa6451791db5240d3ccf',
        'adapters/robotwin.py':'640686d9bb3a20328f54daf8de291fdaf7c6c92d3e0805036d0057e711b5b5ec'}
    path=Path(run.__file__).resolve().parent
    for rel,digest in expected.items():
        if sha256((path/rel).read_bytes()).hexdigest()!=digest:raise RuntimeError(rel+' mismatch')

@contextmanager
def overlap(run):
    compatible(run)
    worker=run.FrozenQwen
    writer=run.write
    one=run.one
    sentinel=object()
    class Pending:
        info=sentinel
        def __init__(self,*args,**kw):
            self.popen=threading.Event()
            self.failure=self.loaded=self.output=self.reset=self.command=None
            self.closed=False
            self.started=CLOCK()
            class Early(worker):
                def _read(that):
                    if not self.popen.is_set():
                        self.spawn=CLOCK()
                        self.popen.set()
                    return super()._read()
            def start():
                try:self.loaded=Early(*args,**kw)
                except BaseException as exc:self.failure=exc
                finally:
                    self.ready=CLOCK()
                    self.popen.set()
            self.thread=threading.Thread(target=start,name='qwen-loader')
            self.thread.start()
            self.popen.wait()
            if not hasattr(self,'spawn'):self.resolve()
        def resolve(self):
            self.thread.join()
            if self.failure is not None:raise self.failure
            if not self.loaded.info.get('ready'):raise RuntimeError('model unavailable')
            return self.loaded
        def receipt(self):
            if self.output is None:return
            # Write once only. The outer startup entry otherwise double counts
            # a background interval when combined with reset_s.
            info=self.resolve().info
            stamp=self.command if self.command is not None else CLOCK()
            common=max(0.,min(self.ready,stamp)-self.reset) if self.reset is not None else 0.
            data=dict(seconds=self.ready-self.started, info=info,
                mode='overlap563', worker_spawn_s=self.spawn-self.started,
                ready_before_reset_done=self.command is not None and self.ready<=stamp,
                prejoin_s=stamp-self.started, transport_wait_s=max(0.,self.ready-stamp),
                estimated_overlap_s=common, to_rollout_s=None if self.command is None else CLOCK()-self.started)
            writer(self.output,data)
            self.output=None
        def close(self):
            if self.closed:return
            self.closed=True
            try:self.receipt()
            finally:
                self.thread.join()
                if self.loaded is not None:self.loaded.close()
    pending=[]
    def factory(*args,**kw):
        if pending:raise RuntimeError('second worker')
        pending.append(Pending(*args,**kw))
        return pending[0]
    def log(path,obj):
        if path.name=='schedule.json':
            if len(obj['jobs'])!=1 or obj['jobs'][0]['suite']!='robotwin':
                raise ValueError('one RoboTwin job per process')
            return writer(path,obj)
        if path.name=='startup.json':
            if len(pending)!=1 or obj['info'] is not sentinel or path.exists():raise RuntimeError('startup collision')
            pending[0].output=path
            return
        return writer(path,obj)
    def trial(job,p,opts,uid):
        if pending!=[p] or p.reset is not None or p.output is None:raise RuntimeError('single job only')
        underlying=run.rollout
        def handoff(env,obs,q,*args,**kw):
            if q is not p or p.command is not None:raise RuntimeError('duplicate handoff')
            p.command=CLOCK()
            actual=p.resolve()
            p.receipt()
            return underlying(env,obs,actual,*args,**kw)
        with patch.object(run,'rollout',handoff):
            p.reset=CLOCK()
            return one(job,p,opts,uid)
    try:
        with patch.object(run,'FrozenQwen',factory),patch.object(run,'write',log),patch.object(run,'one',trial):
            yield
    finally:
        for p in pending:p.close()
