"""AirDive isolated geometry accelerator. Enable only in a dedicated single-threaded process.

Adapted from PyRUA-Lean hosts/robodojo_sight.py, Copyright 2026 PyRUA-Lean
Contributors, Apache-2.0. See LICENSE.pyrualean and NOTICE.pyrualean.
Changes: retain upstream box clipping, use CPU kernels for individual samples,
and reuse identical coarse/fine match queries inside one measurement.
"""
import ctypes as ct
import hashlib
from contextlib import contextmanager
from pathlib import Path
import math
import numpy as np

SOURCE_SHA='990bc8162c39e10506f29ef0eb9b5156c55ef9a7cd18890b007ba6d1cb769265'
C=ct.CDLL(str(Path(__file__).resolve().with_name('_sight_cpu.so')))
I,D=ct.c_int,ct.c_double
F64=np.ctypeslib.ndpointer(dtype=np.float64,flags=('C_CONTIGUOUS','ALIGNED'))
F32=np.ctypeslib.ndpointer(dtype=np.float32,flags=('C_CONTIGUOUS','ALIGNED'))
U8=np.ctypeslib.ndpointer(dtype=np.bool_,flags=('C_CONTIGUOUS','ALIGNED'))
C.ray_hits.restype=None
C.ray_hits.argtypes=[I]*4+[D]*2+[F64]*9
C.shadow_coverage.restype=I
C.shadow_coverage.argtypes=[I]*4+[D,F64,U8,F64,F64,F64]
C.sample_mask.restype=None
C.sample_mask.argtypes=[I]*3+[D,F32]+[F64]*4

def a(x):
    return np.ascontiguousarray(x,dtype=np.float64)

def grid_ok(g):
    return g.nx>0 and g.ny>0 and 0<g.nx*g.ny<2**30 and g.cell>0 and g.lo.shape==(2,)

def march(view, rows, cols, solid):
    g = solid.grid
    if not grid_ok(g) or solid.high.shape!=solid.low.shape or solid.high.shape!=(g.nx*g.ny,):
        raise ValueError('malformed occupancy grid')
    d=a(view.rays(rows,cols))
    p=a(view.pos)
    if d.shape!=(len(rows),3) or p.shape!=(3,) or len(rows)>=2**29:
        raise ValueError('malformed rays')
    t0=np.zeros(len(rows))
    t1=np.full(len(rows),50.)
    out=np.full(len(rows),np.nan)
    exists=solid.cells
    if not exists.any():
        return out
    floor=float(np.nanmin(solid.low[exists]))
    ceil=float(np.nanmax(solid.high[exists]))
    lower=[*g.lo,g.base_z+floor-1e-4]
    upper=[g.lo[0]+g.nx*g.cell,g.lo[1]+g.ny*g.cell,g.base_z+ceil+1e-4]
    with np.errstate(divide='ignore',invalid='ignore'):
        for axis in range(3):
            u=(lower[axis]-p[axis])/d[:,axis]
            v=(upper[axis]-p[axis])/d[:,axis]
            parallel=np.abs(d[:,axis])<1e-12
            inside=lower[axis]<=p[axis]<=upper[axis]
            near=np.where(parallel,-np.inf if inside else np.inf,np.minimum(u,v))
            far=np.where(parallel,np.inf if inside else -np.inf,np.maximum(u,v))
            t0,t1=np.maximum(t0,near),np.minimum(t1,far)
    valid=t1>=t0
    if not valid.any():
        return out
    length=np.linalg.norm(d,axis=1)*np.where(valid,t1-t0,0.)
    count=int(min(400,max(2,math.ceil(float(length.max())/(g.cell*.8))+1)))
    C.ray_hits(len(rows),count,g.nx,g.ny,g.base_z,g.cell,a(g.lo),a(solid.low),a(solid.high),
               p,d,t0,t1,np.linspace(0.,1.,count),out)
    return out

def sample(sight,field,xyz,outside):
    r,c,d=sight.view.project(xyz)
    h,w=field.shape
    if min(h,w)<2 or h*w>=2**30 or r.size>=2**29 or r.shape!=c.shape or c.shape!=d.shape:
        raise ValueError('malformed projection')
    out=np.empty(r.shape,dtype=np.float64)
    C.sample_mask(r.size,h,w,outside,np.ascontiguousarray(field),a(r),a(c),a(d),out)
    return out

def cover(head,solid,shadow,mincells):
    cells=solid.cells
    if cells.sum()<mincells:
        return 0.0
    g=solid.grid
    if (not grid_ok(g) or cells.shape!=(g.nx*g.ny,) or shadow.shape!=(len(shadow),2)
            or not 0<len(shadow)<2**29 or head.view.pos.shape!=(3,)):
        raise ValueError('malformed shadow')
    height=float(np.nanmax(solid.high[cells]))
    foot=head.view.pos[:2]
    above=head.view.pos[2]-g.base_z
    scale=above/max(above-height,1e-6)
    reach=float(np.linalg.norm(shadow-foot,axis=1).max())*(1.-1./scale)
    samples=np.linspace(1./scale,1.,max(2,int(reach/g.cell)+2))
    return C.shadow_coverage(len(shadow),len(samples),g.nx,g.ny,g.cell,a(g.lo),np.ascontiguousarray(cells),
                             a(foot),a(shadow),samples)/len(shadow)

@contextmanager
def accelerate(s):
    """Scope to the supplied upstream module in an isolated benchmark process."""
    if hashlib.sha256(Path(s.__file__).read_bytes()).hexdigest()!=SOURCE_SHA:
        raise ValueError('unknown sight source')
    old=s._march,s.Sight._sample,s._head_cover,s._match,s.measure
    cache=None
    def match(view,obj,px):
        if cache is None:
            return old[3](view,obj,px)
        # Cache only exact object identity. Holding each key keeps identity unique.
        key=(id(view),id(obj),id(px))
        if key not in cache:
            cache[key]=(view,obj,px,old[3](view,obj,px))
        return cache[key][-1]
    def measure(*args,**kwargs):
        nonlocal cache
        previous=cache
        try:
            cache={}
            return old[4](*args,**kwargs)
        finally:
            cache=previous
    try:
        s._march,s.Sight._sample,s._match,s.measure=march,sample,match,measure
        s._head_cover=lambda h,o,p:cover(h,o,p,s.MIN_CELLS)
        yield
    finally:
        s._march,s.Sight._sample,s._head_cover,s._match,s.measure=old
