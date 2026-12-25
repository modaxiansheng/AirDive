"""Ground an unambiguous horizontal drawer bar in the same left RGB-D that the VLM sees."""
from dataclasses import asdict
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
import math
import numpy as np
import cv2
from airdive.geometry import crop
from airdive.planner import PlanningError, Stream
from airdive.control import Servo
from scripts import fixture_routes as geom
from selection import side_for
from policy import check_proposal


def need(c,reason):
    if not c:raise PlanningError(reason)


def validate(o):
    m=o.camera;hand=o.arms['right']
    need(side_for(o.instruction) in (-1,1),'not a qualified drawer instruction')
    need(m.depth.shape==(256,256)and m.rgb.shape==(256,256,3) and m.rgb.dtype==np.uint8 and np.ptp(m.rgb)>0,'missing primary')
    need(m.K.shape==(3,3)and m.T.shape==(4,4)and np.isfinite(m.K).all() and np.isfinite(m.T).all(),'invalid calibration')
    need(np.allclose(m.K[2],[0,0,1])and 0<m.K[0,2]<256 and 0<m.K[1,2]<256 and
         min(m.K[0,0],m.K[1,1])>0 and np.allclose(m.T[3],[0,0,0,1]) and
         np.allclose(m.T[:3,:3].T@m.T[:3,:3],np.eye(3),atol=.0001) and np.linalg.det(m.T[:3,:3])>.999,'invalid calibration')
    need(np.isfinite([o.table_z,*hand.xyz,hand.opening]).all()and 0<=hand.opening<=1 and
         .15<hand.xyz[2]-o.table_z<.7,'unsupported initial hand or table')
    need(np.mean(np.isfinite(m.depth)&(m.depth>0))>=.8,'invalid depth')
    need(np.linalg.norm(m.T[:2,2])>.5,'top down view')


def panel(o,c,v,info):
    # Horizontal direction is measured from surrounding vertical surfaces, never a scene axis.
    f=np.r_[o.camera.T[:2,2],0.]; f/=np.linalg.norm(f)
    dx=(c[1:-1,2:]-c[1:-1,:-2]);dy=(c[2:,1:-1]-c[:-2,1:-1])
    normals=np.cross(dx,dy);normals/=np.maximum(np.linalg.norm(normals,axis=2,keepdims=True),1e-10)
    horiz=(np.abs(normals[:,:,2])<.05)&(normals@f>.91)&(np.linalg.norm(dx,axis=2)<.03)&(np.linalg.norm(dy,axis=2)<.03)
    normals=normals[horiz&v[1:-1,1:-1]]
    need(len(normals)>=250,'insufficient vertical support')
    n=np.r_[np.median(normals[:,:2],axis=0),0.]
    n/=np.linalg.norm(n)
    need(n@f>.91,'oblique vertical support')
    tan=np.cross(geom.UP,n)
    diff=c-o.arms['right'].xyz
    depth=diff@n;side=(diff@tan)*side_for(o.instruction)
    dense=np.zeros_like(v);dense[1:-1,1:-1]=horiz
    dense&=v&(side>.03)&(side<.85)&(depth>-.12)&(depth<.60)
    dd=depth[dense]
    need(len(dd)>=120,'insufficient panel on requested side')
    edges=np.arange(-.122,.604,.002)
    hist=np.histogram(dd,edges)[0]
    window=np.convolve(hist,[1,1,1],mode='same')
    i=int(np.argmax(window));ref=(edges[i]+edges[i+1])*.5
    plane=np.median(dd[abs(dd-ref)<.003])
    need(np.isfinite(plane) and window[i]>=120,'unresolved panel depth')
    info.update(panel_pixels=int(window[i]),normal=n.tolist(),panel_range=float(plane))
    return n,tan,depth,side,plane


def fit(o,info):
    validate(o)
    c,valid=crop(o.camera,(0,0,1000,1000))
    hand=o.arms['right'].xyz
    v=valid&(c[:,:,2]>o.table_z-.65)&(c[:,:,2]<o.table_z-.055)
    n,tan,d,u,plane=panel(o,c,v,info)
    z=c[:,:,2];rise=plane-d
    mask=v&(u>.015)&(u<.85)&(rise>.012)&(rise<.085)
    count,ll,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    candidates=[]
    for j in range(1,count):
        a,b,w,h,total=stats[j]
        if total<8:continue
        m=ll==j
        lo,hi=np.quantile(u[m],[.03,.97]);dz=np.ptp(np.quantile(z[m],[.03,.97]))
        if hi-lo>.035 and hi-lo>2*dz and dz<.05:
            candidates.append((m,float(lo),float(hi),min(a,b,256-a-w,256-b-h)))
    info['horizontal_regions']=len(candidates)
    need(len(candidates)==1,'ambiguous or absent horizontal bar')
    m,lo,hi,margin=candidates[0]
    width=hi-lo
    need(.065<width<.36 and margin>=3 and m.sum()>=30 and lo>.055,'partial, near center or clipped bar')
    # A thin cylindrical front has a gently curved spine and recessed attachments.
    mid=(lo+hi)*.5;centre=m&(abs(u-mid)<min(.020,width*.2))
    need(centre.sum()>=14 and np.ptp(u[centre])>.026,'unsupported bar midpoint')
    x=d[centre];y=z[centre]
    q=np.c_[x-x.mean(),y-y.mean()]
    a,b,j=np.linalg.lstsq(np.c_[2*q,np.ones(len(q))],(q*q).sum(axis=1),rcond=None)[0]
    radius=math.sqrt(max(0.,j+a*a+b*b))
    residual=float(np.sqrt(np.mean((np.linalg.norm(q-[a,b],axis=1)-radius)**2)))
    distance=x.mean()+a;height=y.mean()+b
    info.update(radius_m=float(radius),residual_m=residual,span_m=width)
    need(.0045<radius<.018 and residual<.002 and np.ptp(x)>.004 and np.ptp(y)>.004,'unresolved bar section')
    # A shallow inset front can differ from the broader fascia. Measure the
    # actual upper and lower backing independently before using its depth.
    nearby=v&(abs(d-plane)<.018)&(abs(u-mid)<.5*width)&(abs(z-height)>.018)&(abs(z-height)<.06)
    need(nearby.sum()>=32,'missing local fascia')
    local=np.median(d[nearby])
    need(abs(local-plane)<=.015,'conflicting panel planes')
    plane=local
    info['backing_m']=float(plane)
    need(.016<plane-distance<.08 and np.ptp(np.quantile(z[m],[.03,.97]))<.035,'insufficient finger clearance')
    for r in (-1,1):
        end=m&((u-mid)*r>width*.32)
        need(end.sum()>=3 and np.median(abs(z[end]-height))<.014,'unbalanced bar')
        # The panel must be independently visible above and below the handle.
        support=v&(abs(d-plane)<.005)&(abs(u-mid)<.5*width)&((z-height)*r>.018)&((z-height)*r<.06)
        need(support.sum()>=16 and np.ptp(u[support])>.5*width,'incomplete vertical backing')
    deck=valid&(abs(z-o.table_z)<.006)&(abs(u-mid)<width*.6)&(abs(d-plane)<.15)
    need(deck.sum()>=16 and np.ptp(u[deck])>.5*width,'countertop not verified')
    point=hand+distance*n+mid*side_for(o.instruction)*tan
    point[2]=height
    approach=point-.12*n+.26*geom.UP
    need(max(np.linalg.norm(hand-p)for p in (point,approach))<.95,'handle out of reach')
    info.update(point=point.tolist(),projection=float(plane-distance+radius),visible=int(m.sum()))
    return geom.Rail(point,n,math.atan2(n[1],n[0])-math.pi/2,float(2*radius),float(plane-distance+radius)),m


def corroborate(candidate,plan,info):
    check_proposal(plan)
    rail,m=candidate
    x,y,r,b=np.asarray(plan.source,dtype=float)*256/1000
    need((r-x)*(b-y)<=.25*256*256,'diffuse proposal')
    iy,ix=np.where(m)
    area=int(np.count_nonzero((ix>=x)&(ix<r)&(iy>=y)&(iy<b)))
    info['inside_source']=area
    direct=area>=8 and area>=len(ix)*.5
    if isinstance(candidate,_Fragment):
        slab=candidate.adjacent
        sy,sx=np.ogrid[:256,:256]
        patch=slab&(sx>=x)&(sx<r)&(sy>=y)&(sy<b)
        _,_,stats,_=cv2.connectedComponentsWithStats(patch.astype('uint8'))
        support=int(np.max(stats[1:,cv2.CC_STAT_AREA],initial=0))
        info.update(adjacent_pixels=support)
        need(direct or (plan.action=='press' and support>=8),'model misses the exposed terminal and its backing')
    else:need(direct,'proposal does not cover the bar')
    return rail


def inspect(o,info):
    try:
        try:
            return fit(o,info)
        except PlanningError as original:
            if str(original) not in ('ambiguous or absent horizontal bar','partial, near center or clipped bar'):
                raise
            extra={}
            try:
                result=occluded(o,extra)
            except PlanningError as ex:
                info['occlusion_refusal']=str(ex)
                raise original
            info.update(extra)
            return result
    except PlanningError:
        raise
    except (ArithmeticError,IndexError,ValueError,TypeError,AttributeError,np.linalg.LinAlgError,cv2.error)as exc:
        raise PlanningError('invalid observation geometry')from exc


def execute(servo,obs,pending,detail):
    info=detail['geometry']={}
    choice=None
    issue=None
    try:choice=inspect(obs,info)
    except PlanningError as exc:issue=str(exc)
    try:
        plan=pending.result()
        detail.update(action=plan.action,source=list(plan.source))
    except PlanningError as exc:
        detail.update(model_rejection=str(exc))
        raise PlanningError(issue or str(exc))
    if issue:raise PlanningError(issue)
    rail=corroborate(choice,plan,info)
    detail['approved']=True
    geom.preapproach(servo,rail)
    if not servo.done:
        need(servo.env.proprio()["right"].opening>=.8,"hand not open after prealignment")
        geom.pull_drawer(servo,rail,approached=True)


def control(env,obs,planner):
    need(side_for(obs.instruction)is not None,'not a qualified drawer instruction')
    servo=Servo(env,env.start,[])
    detail={'at_step':0,'instruction':obs.instruction,'approved':False}
    trace=Stream();failure=None
    with ThreadPoolExecutor(max_workers=1)as pool:
        answer=pool.submit(planner.predict,obs.camera.rgb,obs.instruction,[],trace)
        try:execute(servo,obs,answer,detail)
        except PlanningError as exc:failure=detail['rejected']=str(exc)
    detail.update(asdict(trace));detail['start_ms']=1000*(detail.pop('started')-env.start)
    return dict(steps=env.steps,budget=env.max_steps,seconds=perf_counter()-env.start,
                first_move_ms=servo.log[0]['start_ms']if servo.log else None,
                plans=[detail],moves=servo.log,route='primary_drawer',failure=failure,auxiliary_rgbd=False)


class _Fragment(tuple):
    """Keep the two-field (rail, mask) interface for callers and replay."""
    def __new__(cls,rail,mask,adjacent):
        result=super().__new__(cls,(rail,mask))
        result.adjacent=adjacent
        return result


def _partial_shape(mask,depth,height,along,inset,away,info):
    """Fit directly on the exposed spine, or verify a flat section against its visible mate."""
    lo,hi=np.quantile(along[mask],[.03,.97])
    width=hi-lo
    # Prefer the inner part of the visible trace, excluding the attachment.
    body=mask&((along-lo if away==1 else hi-along)>.15*width)
    x,y=depth[body],height[body]
    spread=np.ptp(np.quantile(height[mask],[.03,.97]))
    if len(x)>=16 and width>=.032 and .006<np.ptp(x)<.030 and np.ptp(y)>.007:
        q=np.c_[x-x.mean(),y-y.mean()]
        a,b,j=np.linalg.lstsq(np.c_[2*q,np.ones(len(q))],(q*q).sum(axis=1),rcond=None)[0]
        radius=math.sqrt(max(0.,j+a*a+b*b))
        centre=float(x.mean()+a)
        level=float(y.mean()+b)
        residual=float(np.sqrt(np.mean((np.linalg.norm(q-[a,b],axis=1)-radius)**2)))
        need(.0045<radius<.018 and residual<.0015 and centre>np.quantile(x,.05)+.004,'weak round section')
        need(.6*radius<spread<2.5*radius and np.min(y)-.002<level<np.max(y)+.002,'unsupported round midpoint')
        info.update(section='round',spine_pixels=int(len(x)))
    else:
        # A flat front does not determine its thickness. Require independently
        # visible, matching hardware on a recessed panel within the SAME frame.
        need(.018<spread<.034 and np.ptp(depth[mask])<.009,'unresolved partial section')
        mate=inset
        need(len(mate)==1,'missing or conflicting matching hardware')
        other=mate[0]
        y0,y1=np.quantile(height[other],[.03,.97])
        ref_span=float(np.ptp(np.quantile(along[other],[.03,.97])))
        front=np.quantile(depth[mask],.15)
        ref_front=np.quantile(depth[other],.15)
        level=float((y0+y1)*.5)
        need(other.sum()>=38 and .07<ref_span<.30 and .018<y1-y0<.036,'insufficient companion section')
        need(abs(front-ref_front)<.003 and abs((y1-y0)-spread)<.006 and
             abs(np.median(height[mask])-level)<.005 and np.ptp(depth[other])<.012,'unmatched companion')
        # Its vertical thickness is measured. The midpoint in depth is
        # estimated as in the contact adapter, not inferred from hidden pixels.
        radius=float(.25*(spread+y1-y0))
        centre=float(front+radius)
        residual=float(abs(front-ref_front))
        info.update(section='flat',mate_visible=int(other.sum()),mate_span_m=ref_span,spine_pixels=int(mask.sum()))
    return centre,level,radius,residual


def occluded(o,info):
    """A physically supported segment and direct evidence of where visibility ends."""
    validate(o)
    c,valid=crop(o.camera,(0,0,1000,1000))
    hand=o.arms['right'].xyz
    z=c[:,:,2]
    v=valid&(z>o.table_z-.65)&(z<o.table_z-.055)
    n,tan,d,u,plane=panel(o,c,v,info)
    side=side_for(o.instruction)
    tangent=side*tan
    rise=plane-d
    groups=[]
    for sign in (1,-1):
        mask=v&(u*sign>.015)&(u*sign<.85)&(rise>.012)&(rise<.085)
        count,ll,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
        parts=[]
        for j in range(1,count):
            a,b,w,h,total=stats[j]
            if total<6:continue
            m=ll==j
            lo,hi=np.quantile(u[m],[.03,.97])
            if hi-lo>.014 and np.ptp(np.quantile(z[m],[.03,.97]))<.055:
                parts.append((m,float(lo),float(hi),int(min(a,b,256-a-w,256-b-h))))
        groups.append(parts)
    targets,opposite=groups
    need(len(targets)==1,'missing or competing partial hardware')
    m,lo,hi,margin=targets[0]
    width=hi-lo
    need(.024<width<.065 and lo>.055 and margin>=3 and m.sum()>=14,'short, central or clipped fragment')
    level=float(np.median(z[m]))
    near=float(np.quantile(d[m],.10))
    dz=float(np.ptp(np.quantile(z[m],[.03,.97])))
    need(.006<dz<.036 and width>dz,'wrong partial aspect')
    # Probe adjacent rays on the same primary depth map. One end must
    # continue into a foreground occluder, the other onto the panel.
    sides=[]
    for sign in (-1,1):
        distances=(lo if sign==-1 else hi)+sign*np.arange(.012,.045,.004)
        line=hand+near*n+distances[:,None]*tangent
        line[:,2]=level
        cam=(line-o.camera.T[:3,3])@o.camera.T[:3,:3]
        need(np.min(cam[:,2])>.1,'fragment out of view')
        uv=cam@o.camera.K.T
        ix,iy=np.rint(uv[:,:2]/uv[:,2:]).astype(int).T
        need(min(ix)>=0 and max(ix)<256 and min(iy)>=0 and max(iy)<256,'image edge fragment')
        depth=o.camera.depth[iy,ix]
        gap=cam[:,2]-depth
        neutral=np.ptp(o.camera.rgb[iy,ix],axis=1)<=14
        front=(gap>.12)&neutral&(np.linalg.norm(c[iy,ix]-hand,axis=1)<.67)&valid[iy,ix]
        background=(gap<-.012)&(gap>-.14)&(abs(d[iy,ix]-plane)<.030)&valid[iy,ix]
        def points(bits):
            return int(len(np.unique(np.c_[ix[bits],iy[bits]],axis=0)))
        sides.append((points(front),points(background)))
    if sides[1][0]>=4 and sides[0][1]>=4:away=1
    elif sides[0][0]>=4 and sides[1][1]>=4:away=-1
    else:raise PlanningError('missing paired occlusion boundary')
    foreground,panel_end=(sides[1],sides[0]) if away==1 else (sides[0],sides[1])
    need(not foreground[1] and panel_end[0]<=1,'mixed occlusion')
    mate=[a for a,b,e,k in opposite if k>=3 and abs(float(np.median(z[a]))-level)<.009]
    centre,height,radius,residual=_partial_shape(m,d,z,u,mate,away,info)
    # Never project an action onto the invisible continuation. The footprint
    # and centre must both lie inside the observed lateral interval.
    mid=(lo+hi)*.5+away*min(width*.16,width*.5-.010)
    need(min(mid-lo,hi-mid)>=.0099,'insufficient pad margin')
    pad=m&(abs(u-mid)<.010)
    need(int(pad.sum())>=8 and np.ptp(u[pad])>=.009 and np.ptp(z[pad])>=.005,'unsupported pinch')
    # Require actual fascia above and below this segment, plus a nearby deck.
    support=v&(abs(u-(lo+hi)*.5)<.08)&(abs(d-plane)<.03)
    heights=[]
    for sign in (-1,1):
        slab=support&((z-level)*sign>.018)&((z-level)*sign<.065)
        need(slab.sum()>=8,'unseen backing')
        sample=float(np.median(d[slab]))
        near_plane=slab&(abs(d-sample)<.004)
        need(near_plane.sum()>=8 and np.ptp(u[near_plane])>.028,'narrow backing')
        heights.append((sample,int(near_plane.sum())))
    need(abs(heights[0][0]-heights[1][0])<.004,'incompatible vertical backing')
    backing=float(np.mean([e[0]for e in heights]))
    gap=backing-centre
    need(.016<gap<.075 and gap>radius+.004,'insufficient clearance')
    deck=valid&(abs(z-o.table_z)<.006)&(abs(u-mid)<.12)&(abs(d-backing)<.16)
    need(deck.sum()>=16 and np.ptp(u[deck])>.045,'missing adjacent counter')
    point=hand+centre*n+mid*tangent
    point[2]=height
    approach=point-.12*n+.26*geom.UP
    need(max(np.linalg.norm(hand-p)for p in (point,approach))<.95,'out of reach')
    info.update(evidence='occluded',horizontal_regions=1,visible=int(m.sum()),span_m=float(width),
        radius_m=float(radius),residual_m=float(residual),point=point.tolist(),projection=float(gap+radius),backing_m=backing,
        pad_pixels=int(pad.sum()),pad_margin_m=float(min(mid-lo,hi-mid)),foreground_pixels=foreground[0],panel_end_pixels=panel_end[1],
        local_above=heights[1][1],local_below=heights[0][1],deck_pixels=int(deck.sum()),clearance_m=float(gap))
    # Permit a model patch on the same fascia as in an edge review, but
    # strictly on the exposed terminal's side and only if locally coherent.
    u0=lo if away==1 else hi
    slab=valid&(abs(d-backing)<.005)&(abs(z-height)<.04)&((u0-u)*away>0)&((u0-u)*away<.055)
    return _Fragment(geom.Rail(point,n,math.atan2(n[1],n[0])-math.pi/2,2*float(radius),float(gap+radius)),m,slab)
