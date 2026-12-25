"""Inspect an unreachable lower competitor. Keep every check on the actionable bar.

This module accepts the current primary frame and an already computed model
proposal. It does not move the arm or retrieve any observation.
"""
import math
from dataclasses import replace
import cv2
import numpy as np
from airdive.planner import PlanningError
from primary import need
import primary,column66

def blocked_description(o,plan,cloud,valid,n,t,plane,m,other,info):
    """Describe only a lower bar which the original detector rejected for reach.

    No rejected contact can be returned for execution. Reject when the original
    fit failed before its final reach test. Check identity from the raw pixels.
    """
    masked=o.camera.depth.copy()
    masked[other]=0.
    isolated=replace(o,camera=replace(o.camera,depth=masked))
    old={}
    try:primary.fit(isolated,old)
    except PlanningError as reason:
        need(str(reason)=='handle out of reach','missing original lower hardware evidence')
    else:raise PlanningError('reachable competitor')
    need(old['horizontal_regions']==1 and np.dot(old['normal'],n)>.99999
            and abs(old['panel_range']-plane)<.002,'different isolated fascia')
    y,x=np.where(m)
    a,b,r,s=np.array(plan.source,dtype=float)*256/1000
    need(len(x)>=30 and ((x>=a)&(x<r)&(y>=b)&(y<s)).all(),'proposal omits lower support')
    need(min(x.min(),y.min(),255-x.max(),255-y.max())>=3,'clipped competitor')
    points=cloud[m]
    hand=o.arms['right'].xyz
    delta=points-hand
    heights=points[:,2]-o.table_z
    nearest=float(np.min(np.linalg.norm(delta,axis=1)))
    ceiling=float(heights.max()+.26)
    info.update(competitor_pixels=int(m.sum()),min_lower_distance_m=nearest,
                max_lower_transfer_m=ceiling)
    # Conservative extra clearance equal to the original largest permitted
    # radius. All raw samples, including the ends, must prove both exclusions.
    need(nearest>.95+.018 and ceiling<-.018,'ambiguous lower reach or height')
    projected=(delta@t)*primary.side_for(o.instruction)
    lo,hi=np.quantile(projected,[.03,.97])
    mid=(lo+hi)*.5
    band=abs(projected-mid)<min(.02,(hi-lo)*.2)
    x=(delta@n)[band]
    y=points[band,2]
    q=np.c_[x-x.mean(),y-y.mean()]
    coeff,_,rank,_=np.linalg.lstsq(np.c_[2*q,np.ones(len(q))],(q*q).sum(axis=1),rcond=None)
    a,b,j=coeff
    radius=math.sqrt(max(0.,j+a*a+b*b))
    rms=float(np.sqrt(np.mean((np.linalg.norm(q-[a,b],axis=1)-radius)**2)))
    need(rank==3 and .0045<radius<.018 and rms<.001 and
         abs(radius-old['radius_m'])<.0001 and abs((hi-lo)-old['span_m'])<.0001
         and abs(rms-old['residual_m'])<.0001,'inconsistent lower cylinder')
    centre=hand+(x.mean()+a)*n+mid*t*primary.side_for(o.instruction)
    centre[2]=y.mean()+b
    need(np.linalg.norm(centre-hand)>.95 and centre[2]+.26<=o.table_z,'insufficient exclusion')
    info.update(lower_span_m=float(hi-lo),lower_radius_m=float(radius),lower_rms_m=rms)
    return centre,2*radius,float(hi-lo)

def inspect(o,plan,info):
    primary.check_proposal(plan)
    need(plan.action=='press' and primary.side_for(o.instruction) in (-1,1),'no side authority')
    need(.4<=o.arms['right'].opening<=1.,'closed hand')
    c,valid,n,t,plane,regions=column66.components(o)
    top,bottom=sorted(regions,key=lambda m:-float(np.median(c[m,2])))
    # All original actionable-model, panel, shape and reach tests.
    upper,e=column66.fit_one(o,plan,top,bottom,n,plane)
    path=column66.clearance(c,valid,o,upper)
    need(path['traversable'],'upper transfer blocked')
    lower,width,span=blocked_description(o,plan,c,valid,n,t,plane,bottom,top,info)
    gap=upper.point-lower
    need(abs(gap@t)<.020 and abs(gap@n)<.008 and gap[2]>.10,'different column')
    need(abs(e['span_m']-span)<.02 and abs(upper.width-width)<.005,'mismatched handles')
    info.update(upper_pixels=e['visible'],upper_span_m=e['span_m'],upper_rms_m=e['residual_m'],
                upper_radius_m=upper.width/2,path=path,upper_reach_m=float(np.linalg.norm(upper.point-o.arms['right'].xyz)),
                depth_gap_m=abs(float(gap@n)),side_gap_m=abs(float(gap@t)),height_gap_m=float(gap[2]))
    return upper

def offer(o,plan,previous_error,detail,*,steps,commands,done,hand):
    """Run only after an otherwise unresolved zero-command refusal."""
    geo=detail.get('geometry')or {}
    refusal=detail.get('recovery')or {}
    review=detail.get('rescue')or {}
    if (type(steps)is not int or steps or commands or done is not False or plan is None or
        detail.get('action')!=plan.action or detail.get('source')!=list(plan.source) or
        not np.array_equal(hand.xyz,o.arms['right'].xyz) or hand.opening!=o.arms['right'].opening or
        previous_error!=column66.REFUSAL or detail.get('approved') is not False or
        detail.get('model_rejection') or geo.get('horizontal_regions')!=2 or
        refusal.get('admitted') is not False or refusal.get('declined')!='no coherent foreground over fascia' or
        review.get('branch')!='column' or review.get('accepted') is not False or
        review.get('declined')!='handle out of reach'):return None
    info={}
    try:rail=inspect(o,plan,info)
    except (PlanningError,ArithmeticError,KeyError,ValueError,TypeError,AttributeError,IndexError,np.linalg.LinAlgError,cv2.error):return None
    return rail,info
