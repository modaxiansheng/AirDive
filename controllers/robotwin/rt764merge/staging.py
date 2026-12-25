"""Align expected and measured height constraints before the first reach."""
import numpy as np
from contextlib import contextmanager
from unittest.mock import patch
import carry
from scripts import twin_table as table
import twin_F

def aligned(point,pinch,table_z,home,peak,trace):
    carry.require(np.isfinite(np.r_[point,pinch,table_z,peak,home]).all(),'unobserved approach height')
    clearance=table_z+max(.10,pinch+peak+.025)+.012
    room=point[2]+.065-clearance
    trace.update(requested_z=float(point[2]),needed_z=float(clearance),anchor_z=float(home),peak=float(peak),margin_m=float(room))
    if room>=0:return point
    candidate=clearance-.065+.010
    carry.require(candidate<=home,'no measured height reserve at home')
    trace.update(adjusted_z=float(candidate),increment_m=float(candidate-point[2]))
    updated=point.copy();updated[2]=candidate
    return updated

@contextmanager
def install(text,events):
    if not carry.relevant(twin_F.parse472(text)):
        yield
        return
    side=twin_F._side472
    grasp=table.grasp
    routed={}
    def traced(frame,p,q,request):
        result=side(frame,p,q,request)
        arm,_,peak=result
        routed.update(obj=p,target=q,arm=arm,peak=peak,home=frame.arms[arm].xyz[2])
        return result
    def lifted(frame,kind,p,q,attempt=0):
        arm,point,yaw,pinch=grasp(frame,kind,p,q,attempt)
        if kind=='can'and not attempt:
            carry.require(routed.get('obj') is p and routed.get('target') is q,'stale path preview')
            record=dict(type='approach575',arm=routed['arm'])
            events.append(record)
            point=aligned(point,pinch,frame.table_z,routed['home'],routed['peak'],record)
        return arm,point,yaw,pinch
    with patch.object(twin_F,'_side472',traced),patch.object(table,'grasp',lifted):
        yield
