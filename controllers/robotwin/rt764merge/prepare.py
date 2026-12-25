"""One public observation, one optional worker, no robot interface on the worker."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
import os
import numpy as np
from airdive.planner import PlanningError

_slot=ContextVar('frame_local_ik',default=None)
ENABLED=frozenset(('away','hinge','bilift','marked'))

def geometry():
    cached=_slot.get()
    if cached is not None:return cached
    from reach620 import Geometry
    return Geometry()

def _work(frame,r,helpers):
    start=perf_counter()
    import reach620
    g=reach620.Geometry()
    details=dict(model_geometry_ms=1000*(perf_counter()-start),state='geometry_only')
    token=_slot.set(g)
    try:
        if r.op=='hinge':
            import metric,mechanism
            try:
                specified,panel=metric.perception(frame.instruction,frame.camera,frame.table_z)
                for hand in (['left','right'] if specified=='free' else [specified]):
                    mechanism.plan(frame,hand,panel,g)
                details['state']='visible_arc'
            except metric.Abstain:
                details['state']='no_clear_arc'
        if r.op=='away':
            scene=helpers.table.scene(frame,helpers.table.Intent(r.items[0],None,''))
            candidates=[o for o in scene if helpers.complete(o) and len(o.points)>=60 and
                .031<o.size[0]<.078 and o.size[0]*1.18<o.size[1]<.14 and
                .012<o.height<.075 and np.ptp(o.points[:,2])<.078]
            if len(candidates)==1:
                try:
                    helpers.surface.select(frame,r,candidates[0].box,None,helpers)
                    details['state']='visible_translation'
                except PlanningError:details['state']='no_complete_translation'
    finally:
        _slot.reset(token)
    entries=frozenset(g.memo)
    calls=dict(hits=0,misses=0)
    verify=g.verify
    def tracked(hand,target,tilt=0.,az=0.):
        key=(hand,*target.xyz,target.yaw,tilt,az)
        calls['hits' if key in entries else 'misses']+=1
        return verify(hand,target,tilt,az)
    g.verify=tracked
    details.update(keys=len(entries),actual_checks=calls,worker_ms=1000*(perf_counter()-start))
    return g,details

@contextmanager
def preview(frame,r,helpers,detail):
    if r.op not in ENABLED:
        yield lambda:None
        return
    if _slot.get() is not None:raise RuntimeError('nested frame precomputation')
    if 'RTROOT'not in os.environ:os.environ['RTROOT']=os.environ['ROBOTWIN_ROOT']
    start=perf_counter()
    token=None
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='nominal_kinematics')as pool:
        future=pool.submit(_work,frame,r,helpers)
        def commit():
            nonlocal token
            if token is not None:raise RuntimeError('reused speculative computation')
            wait=perf_counter()
            model,ev=future.result()
            ev.update(wait_ms=1000*(perf_counter()-wait),joined_ms=1000*(perf_counter()-start))
            detail['ik_overlap']=ev
            token=_slot.set(model)
        try:yield commit
        finally:
            if token is not None:_slot.reset(token)
            else:
                # Even a vision refusal joins its CPU work and keeps it separate from timing.
                model,ev=future.result()
                detail['ik_overlap']=dict(ev,discarded=True,joined_ms=1000*(perf_counter()-start))
