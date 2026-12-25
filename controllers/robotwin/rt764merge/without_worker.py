"""Optional single job transport for the dual grasp program that never requests a model."""
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch
import sys,json
from pathlib import Path
import entry559,compose559
class NoModel:
    def __init__(self,*a,**kw):
        self.info={'type':'geometry_only','weights_loaded':False,'calls':0}
    def __getattr__(self,name):
        if name in ('close',):return lambda:None
        raise RuntimeError('attempted to call a model from a geometry-only instruction')
def select(instruction):
    if not isinstance(instruction,str)or not instruction.strip():return False
    r=compose559.parse(instruction)
    return bool(r and r.op=='two_body_flank')
def admitted(rows):
    if len(rows)!=1:return False
    row=rows[0]
    return row.get('suite')=='robotwin'and row.get('expert_check')is False and select(row.get('instruction'))
@contextmanager
def dispatch(run,job):
    entry559.overlap.compatible(run)
    if not admitted([job]):
        with entry559.overlap.overlap(run):yield
        return
    write=run.write;one=run.one
    log=[];started=perf_counter()
    def writer(path,obj):
        if path.name=='schedule.json':
            if obj['jobs']!=[job]:raise RuntimeError('different scheduled request')
            obj=dict(obj,configured_weights=obj['weights'],weights=None,backend='geometry_only')
        elif path.name=='startup.json':
            if log or obj['info']!={'type':'geometry_only','weights_loaded':False,'calls':0}:
                raise RuntimeError('unexpected geometry startup')
            log.append((path,obj))
            return
        write(path,obj)
    def check(job0,model,args,uid):
        if job0!=job or type(model)is not NoModel or len(log)!=1:raise RuntimeError('single program required')
        core=run.rollout
        def handoff(env,obs,q,*a,**kw):
            if q is not model or obs.instruction!=job['instruction']or not select(obs.instruction):
                raise RuntimeError('command mismatch')
            log_path,data=log.pop()
            if log_path.exists():raise RuntimeError('duplicate receipt')
            data=dict(data,mode='geometry_only',prejoin_s=0.,worker_spawn_s=None,transport_wait_s=0.,
                      to_rollout_s=perf_counter()-started)
            write(log_path,data)
            result=core(env,obs,q,*a,**kw)
            if result.get('plans')!=[]or result.get('recovery_route')!='two_body_flank' or result.get('recipe549',{}).get('op')!='two_body_flank':
                raise RuntimeError('unexpected route in geometry-only branch')
            return dict(result,visual_model_calls=0,bootstrap='geometry_only')
        with patch.object(run,'rollout',handoff):return one(job0,model,args,uid)
    with patch.object(run,'FrozenQwen',NoModel),patch.object(run,'write',writer),patch.object(run,'one',check):yield
def main():
    run=entry559.twin.run
    jobs=Path(sys.argv[sys.argv.index('--jobs')+1])
    rows=[json.loads(line)for line in jobs.read_text().splitlines()if line.strip()]
    if len(rows)!=1:raise RuntimeError('one job required')
    if not admitted(rows):return entry559.main()
    if '--weights'not in sys.argv:raise RuntimeError('explicit local mode required')
    entry559.twin.cv2.setNumThreads(1)
    with patch.object(entry559.twin.robotwin,'_action',entry559.twin.action),patch.object(run,'rollout',entry559.rollout),dispatch(run,rows[0]):
        run.main()
