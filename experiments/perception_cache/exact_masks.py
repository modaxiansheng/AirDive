"""AirDive candidate-only front-end for a deterministic frozen SAM3 instance.

Create one ExactMasks(segmenter) per native reset. Pass the instance to the
controller, keep ownership of the underlying segmenter in the batch process.
"""
from collections import OrderedDict
from copy import deepcopy
from time import monotonic
from types import SimpleNamespace
import numpy as np


class ExactMasks:
    """Byte-exact, bounded, episode-local memoization. Single-threaded control."""

    def __init__(self, segmenter, *, max_bytes=48 << 20, max_entries=48):
        if type(max_bytes) is not int or type(max_entries) is not int or min(max_bytes,max_entries)<0:
            raise ValueError('bad mask cache limit')
        self.segmenter=segmenter
        self.max_bytes=max_bytes
        self.max_entries=max_entries
        self._cache=OrderedDict()
        self.byte_count=0
        self.calls=self.hits=self.cache_hits=self.backend_calls=0
        self.elapsed=0.

    @property
    def proc(self):
        return self.segmenter.proc

    @property
    def info(self):
        return dict(self.segmenter.info,mask_cache='episode-rgb-exact')

    def stats(self):
        return dict(requests=self.calls,found=self.hits,backend_calls=self.backend_calls,
                    cache_hits=self.cache_hits,elapsed_s=self.elapsed,entries=len(self._cache),
                    payload_bytes=self.byte_count)

    def clear(self):
        self._cache.clear()
        self.byte_count=0

    def segment(self,image,text_prompt=None,min_score=.2,*,point=None):
        start=monotonic()
        try:
            pixels=np.asarray(image)
            if pixels.ndim!=3 or pixels.shape[2] not in (3,4) or pixels.dtype!=np.uint8:
                raise ValueError('expected uint8 RGB image')
            h,w=pixels.shape[:2]
            if not(0<h<=4096 and 0<w<=4096 and 0<=float(min_score)<=1):
                raise ValueError('invalid shape or score threshold')
            if (point is None)==(text_prompt is None):
                raise ValueError('supply one point or phrase')
            if point is not None:
                point=tuple(map(int,point))
                if len(point)!=2 or not (0<=point[0]<h and 0<=point[1]<w):
                    raise ValueError('invalid pixel')
            elif not isinstance(text_prompt,str) or not text_prompt.strip() or len(text_prompt)>1024:
                raise ValueError('invalid phrase')
            proc=getattr(self.segmenter,'proc',None)
            if hasattr(self.segmenter,'proc') and (proc is None or proc.poll() is not None):
                self.clear()
                raise RuntimeError('segmentation worker unavailable')
            # The upstream transport consumes RGB only, never alpha. Full bytes
            # are compared after normal dict lookup, including on hash collision.
            key=(h,w,text_prompt,point,float(min_score),pixels[...,:3].tobytes())
            if key in self._cache:
                self._cache.move_to_end(key)
                self.cache_hits+=1
                item=self._cache[key][1]
            else:
                self.backend_calls+=1
                result=self.segmenter.segment(pixels,text_prompt=text_prompt,min_score=float(min_score),
                                              point=None if point is None else list(point))
                mask=None
                if result.found:
                    arr=np.asarray(result.mask)
                    if arr.shape!=(h,w) or arr.dtype!=np.bool_ or not arr.any():
                        raise ValueError('invalid SAM3 mask')
                    mask=np.packbits(arr).tobytes()
                item=(bool(result.found),result.score,deepcopy(result.box),result.reason,mask)
                payload=len(key[-1])+(len(mask) if mask else 0)
                if self.max_entries and payload<=self.max_bytes:
                    while self._cache and (self.byte_count+payload>self.max_bytes or len(self._cache)>=self.max_entries):
                        self.byte_count-=self._cache.popitem(last=False)[1][0]
                    self._cache[key]=(payload,item)
                    self.byte_count+=payload
            found,score,box,reason,mask=item
            self.calls+=1
            self.hits+=int(found)
            if mask is not None:
                mask=np.unpackbits(np.frombuffer(mask,dtype=np.uint8),count=h*w).reshape(h,w).astype(bool)
            return SimpleNamespace(found=found,score=score,box=deepcopy(box),reason=reason,mask=mask)
        finally:
            self.elapsed+=monotonic()-start
