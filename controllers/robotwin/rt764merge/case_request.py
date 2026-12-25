"""One same-frame local question for a strongly supported missing association. Never makes movements."""
from dataclasses import asdict,replace
from time import perf_counter
import numpy as np
from airdive.planner import Stream,PlanningError
from case_proposal import need,fallback,validate

def propose(o,previous,reason,ctl,surface,model,*,plans_left,steps,deadline,record):
    need(steps==0 and plans_left>=1 and not record,'second read not eligible')
    need(previous and previous.source and previous.action=='lift','expected source query')
    need(np.isfinite(deadline)and perf_counter()<deadline,'past time limit')
    ask=fallback(o,previous.source,reason,ctl)
    rgb=o.camera.rgb
    h,w=rgb.shape[:2]
    x,y,u,v=np.asarray(ask.crop)*[w/1000,h/1000,w/1000,h/1000]
    x0,y0,x1,y1=int(np.floor(x)),int(np.floor(y)),int(np.ceil(u)),int(np.ceil(v))
    need(0<=x0<x1<=w and 0<=y0<y1<=h and min(x1-x0,y1-y0)>=28,'bad bounds')
    crop=np.array(rgb[y0:y1,x0:x1],copy=True,order='C')
    need(crop.dtype==np.uint8 and crop.shape==(y1-y0,x1-x0,3),'unexpected RGB')
    raw=(x0*1000/w,y0*1000/h,x1*1000/w,y1*1000/h)
    ask=replace(ask,crop=raw)
    need(perf_counter()<deadline,'past time limit')
    trace=Stream()
    record.update(query=ask.query,pixels=[x0,y0,x1,y1],hint=list(ask.rectangle),additional_cameras=0,same_frame=True)
    try:
        answer=model.predict(crop,ask.query,[],trace)
        need(perf_counter()<deadline,'past time limit')
        need(answer and answer.action=='lift' and tuple(answer.source)==tuple(answer.destination),'inconsistent crop response')
        # FrozenQwen accepts the action from language before examining the raw response.
        from airdive.qwen import ACTION
        need(all(x.lower()=='lift' for x in ACTION.findall(trace.text)),'conflicting crop action')
        evidence,src,pose=validate(o,ask,answer.source,ctl,surface)
        need(perf_counter()<deadline,'past time limit')
        record.update(answer=list(answer.source),rect=list(src.box),hand=pose[0])
        return evidence,src,pose
    except PlanningError as e:
        record.update(reason=str(e));raise
    finally:
        record.update(trace=asdict(trace),elapsed_ms=1000*(perf_counter()-trace.started),late=bool(perf_counter()>=deadline))
