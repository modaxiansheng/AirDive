"""Isolated AirDive RGB perception caches. No model change or action synthesis."""
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
import numpy as np
import struct

def _containers(x):
    # Prompt heads attach fields to dictionaries and lists. Share only frozen
    # feature storage produced by the pinned image model.
    if type(x) is dict:
        return {k:_containers(v)for k,v in x.items()}
    if type(x) is list:
        return [_containers(v)for v in x]
    if type(x) is tuple:
        return tuple(_containers(v)for v in x)
    return x

def install_images(engine, module):
    """Recycle up to three exact RGB backbone states within a reset only."""
    proc=engine._processor
    image=proc.set_image
    cache=OrderedDict()
    stats=dict(encoded=0, reused=0)
    def encode(rgb,*a,**kw):
        if a or kw:return image(rgb,*a,**kw)
        key=rgb.mode, rgb.size, rgb.tobytes()
        if key not in cache:
            if len(cache)>=3:cache.popitem(last=False)
            cache[key]=image(rgb)
            stats["encoded"]+=1
        else:
            cache.move_to_end(key)
            stats["reused"]+=1
        return _containers(cache[key])
    proc.set_image=encode
    def clear():
        cache.clear()
        engine._digest=engine._state=None
        stats.update(encoded=0,reused=0)
    # Preserve the host's CPU float32 argmax/ties. Copy just one full-resolution
    # mask to the host for tensor-backed candidates.
    select=module.select_top
    def top(masks,scores,boxes,min_score):
        if (masks is None or scores is None or isinstance(masks,np.ndarray)
            or masks.ndim not in (3,4) or (masks.ndim==4 and masks.shape[1]!=1)):
            return select(masks,scores,boxes,min_score)
        raw=module._array(scores).reshape(-1)
        if len(raw)!=masks.shape[0] or not raw.size or (boxes is not None and (boxes.ndim!=2 or len(boxes)!=len(raw))):
            return select(masks,scores,boxes,min_score)
        i=int(np.argmax(raw))
        b=None if boxes is None else boxes[i:i+1]
        return select(masks[i:i+1],raw[i:i+1],b,min_score)
    module.select_top=top
    return clear,stats

def _sight(v):
    cam=v.view
    k=tuple(float(t)for t in (cam.fx,cam.fy,cam.cx,cam.cy))
    return (cam.shape,struct.pack('4d',*k),cam.pose.tobytes(),v.mask.shape,
            np.packbits(v.mask).tobytes(),np.packbits(v.robot).tobytes())
@contextmanager
def repeat_geometry(s,capacity=12):
    """Single process only. All masks, calibration, world plane and priors must match."""
    original=s.measure
    sentinel=object()
    cache=OrderedDict()
    stats=dict(calls=0,hits=0)
    def measure(head,others=(),base_z=sentinel,known=None):
        if base_z is sentinel:base_z=s.kin.TABLE_Z
        if s.TRACE is not None:
            return original(head,others,base_z=base_z,known=known)
        k=(_sight(head),tuple((_sight(z),) if isinstance(z,s.Sight) else tuple(map(_sight,z))for z in others),
           struct.pack('d',float(base_z)),tuple(known) if known is not None else None)
        stats['calls']+=1
        if k in cache:
            cache.move_to_end(k)
            stats['hits']+=1
            return deepcopy(cache[k])
        result=original(head,others,base_z=base_z,known=known)
        if len(cache)>=capacity:cache.popitem(last=False)
        cache[k]=deepcopy(result)
        return result
    try:
        s.measure=measure
        yield stats
    finally:
        s.measure=original
        cache.clear()
