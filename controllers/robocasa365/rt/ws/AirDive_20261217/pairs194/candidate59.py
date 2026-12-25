"""A bounded open-hand view change, enabled only after an initial geometric refusal."""
from dataclasses import replace
from types import SimpleNamespace
import math
import numpy as np
import cv2
import primary
from airdive.geometry import crop
from airdive.planner import PlanningError
from policy import check_proposal
from selection import side_for
from scripts import fixture_routes as geom
from primary import need,validate,panel

BEFORE=primary.execute
ELIGIBLE=('ambiguous or absent horizontal bar','partial, near center or clipped bar')

def pixel_box(plan,shape):
    check_proposal(plan)
    h,w=shape
    x,y,r,b=np.rint(np.array(plan.source)*np.array([w,h,w,h])/1000).astype(int)
    need(0<=x<r<=w and 0<=y<b<=h and (r-x)*(b-y)<.25*w*h,'invalid local proposal')
    m=np.zeros(shape,dtype=bool)
    m[y:b,x:r]=True
    return m

def grid(cam,points):
    p=(points-cam.T[:3,3])@cam.T[:3,:3]
    need(np.isfinite(p).all()and np.min(p[:,2])>.1,'bad projected input')
    q=p@cam.K.T
    x,y=np.rint(q[:,:2]/q[:,2:]).astype(int).T
    ok=(x>=0)&(x<cam.depth.shape[1])&(y>=0)&(y<cam.depth.shape[0])
    return x[ok],y[ok],p[ok,2]

def clear(points,valid,hand,goal):
    delta=goal-hand
    length=np.linalg.norm(delta)
    need(.1<length<.65,'view travel outside limit')
    t=np.clip(((points-hand)@delta)/(length**2),0.,1.)
    clearance=np.linalg.norm(points-hand-t[:,:,None]*delta,axis=2)
    beyond=valid&(np.linalg.norm(points-hand,axis=2)>.13)
    need(beyond.sum()>=250 and not np.any(beyond&(clearance<.09)),'obstacle near proposed view path')

def prepare(o,plan,log):
    primary.validate(o)
    hand=o.arms['right'].xyz
    need(o.arms['right'].opening>=.4,'hand closed')
    side=side_for(o.instruction)
    box=pixel_box(plan,o.camera.depth.shape)
    cloud,valid=crop(o.camera,(0,0,1000,1000))
    rel=cloud[:,:,2]-o.table_z
    below=valid&(rel>-.65)&(rel<-.055)
    n,t,d,a,p=primary.panel(o,cloud,below,{})
    need(-.06<p<.22,'uncertain panel clearance')
    tangent=side*t
    # Ray fan across the upper fascia. Verify the visible near surface is connected.
    lateral=np.arange(.06,.76,.018)
    heights=np.arange(.065,.223,.015)
    uv=np.array(np.meshgrid(lateral,heights)).reshape(2,-1).T
    fan=hand+n*p+tangent*uv[:,0,None]
    fan[:,2]=o.table_z-uv[:,1]
    x,y,z=grid(o.camera,fan)
    close=valid&(d<-.09)&(d>-.72)&(rel>-.10)&(rel<.85)&(o.camera.depth<.90)
    _,labels,stats,_=cv2.connectedComponentsWithStats(close.astype('uint8'))
    under=close[y,x]&(z-o.camera.depth[y,x]>.12)
    ids,cnt=np.unique(labels[y[under],x[under]],return_counts=True)
    need(len(ids)>0,'no coherent foreground over fascia')
    k=int(ids[np.argmax(cnt)])
    front=labels==k
    count=int(np.sum(front[y,x]&under))
    panel=int(np.sum((abs(d[y,x]-p)<.012)&valid[y,x]))
    src=int((box&front).sum())
    same=int((box&valid&(a>.03)&(a<.85)&(abs(d-p)<.08)&(rel<-.035)&(rel>-.3)).sum())
    log.update(coverage=count,fan=len(x),panel=panel,blocker_pixels=int(stats[k,4]),
               proposal_on_foreground=src,proposal_on_panel=same)
    need(len(x)>=180 and count>=.15*len(x) and panel>=20 and stats[k,4]>=100,
         'insufficient occlusion or panel support')
    need(src>=16 or same>=8,'no model evidence on the occluder or requested panel')
    # Move away from that side, over the visible counter, without approaching its front.
    counter=valid&(a<-.025)&(a>-.80)&(abs(rel)<.008)&(abs(d-p)<.20)
    need(counter.sum()>=200,'missing opposite support')
    span=-float(np.quantile(a[counter],.05))
    shift=min(.43,.75*span)
    need(shift>=.28,'insufficient observed room')
    patch=counter&(abs(a+shift)<.065)
    need(patch.sum()>=38 and np.ptp(d[patch])>.045,'missing lateral surface')
    goal=hand-shift*tangent+min(0.,p-.10)*n
    goal[2]=o.table_z+.16
    need(hand[2]-o.table_z>=.20 and goal[2]-o.table_z>.15 and
         goal[2]<=hand[2] and (goal-hand)@n<.001,'unsafe observation position')
    clear(cloud,valid,hand,goal)
    log.update(shift_m=shift,deck_pixels=int(patch.sum()),target=goal.tolist(),panel_m=float(p))
    return goal,n,front,box

def checked(o,new,plan,n,front,box,log):
    need(o.instruction==new.instruction and new.table_z==o.table_z and new.arms['right'].opening>=.8,
         'unexpected sensor or closed hand')
    need(np.allclose(o.camera.K,new.camera.K,rtol=0,atol=1e-8)and
         np.linalg.norm(new.camera.T[:3,3]-o.camera.T[:3,3])<.02 and
         np.linalg.norm(new.camera.T[:3,:3]-o.camera.T[:3,:3])<.06,'unexpected camera displacement')
    # The original right-hand reset anchor defines the side, never the moving hand.
    evidence=log['fresh']={}
    current=replace(o,camera=new.camera)
    rail,m=inspect_revealed(current,evidence,new.arms['right'].xyz)
    need('evidence'not in evidence and evidence['visible']>=30,'fresh support still partial')
    need(rail.inward@n>.995,'inconsistent front normal')
    points,valid=crop(new.camera,(0,0,1000,1000))
    x,y,z=grid(o.camera,points[m&valid])
    need(len(x)>=.9*m.sum(),'incomplete geometric registration')
    reveal=front[y,x]&(z-o.camera.depth[y,x]>.12)
    count=len(np.unique(np.c_[x[reveal],y[reveal]],axis=0))
    direct=int(box[y,x].sum())
    log.update(previously_blocked=count,direct_pixels=direct,registered=len(x))
    need(count>=8 and 2*count>=len(x),'new region not previously occluded')
    need((direct>=8 and 2*direct>=len(x))or
         (plan.action=='press' and (box&front).sum()>=16 and 3*count>=2*len(x)),
         'proposal not linked to newly visible region')
    # A common occluder alone cannot corroborate a newly inferred grasp.
    # If no direct overlap, require a connected patch of the same exposed
    # backing inside the ORIGINAL box, adjacent to the revealed bar.
    if 'backing_review' in evidence and not (direct>=8 and 2*direct>=len(x)):
        surface,usable=crop(o.camera,(0,0,1000,1000))
        diff=surface-rail.point
        tangent=np.cross(geom.UP,rail.inward)*side_for(o.instruction)
        lateral=diff@tangent+evidence['backing_review']['shift_m']
        distance=(surface-o.arms['right'].xyz)@rail.inward
        patch=box&usable&(abs(diff[:,:,2])<.06)&(abs(distance-evidence['backing_m'])<.004)
        patch&=(abs(lateral)<min(.12,1.5*evidence['span_m']))
        _,_,stats,_=cv2.connectedComponentsWithStats(patch.astype('uint8'))
        supported=int(np.max(stats[1:,cv2.CC_STAT_AREA],initial=0))
        evidence['backing_review']['proposal_support']=supported
        need(supported>=8,'no verified proposal on nearby backing')
    start=rail.point-.12*rail.inward+.26*geom.UP
    hand=new.arms['right'].xyz
    need(np.linalg.norm(start-hand)<.94 and min(hand[2],start[2])>o.table_z+.08,'unsafe return to approach')
    # Require observed clearance for the high approach, even after moving.
    delta=start-hand
    need(np.linalg.norm(delta)>.03,'uncertain approach')
    along=np.clip((points-hand)@delta/(delta@delta),0.,1.)
    near=np.linalg.norm(points-hand-along[:,:,None]*delta,axis=2)
    need(not (valid&(np.linalg.norm(points-hand,axis=2)>.13)&(near<.075)).any(),'approach obstacle')
    return rail

def execute(servo,o,pending,detail):
    try:
        return BEFORE(servo,o,pending,detail)
    except PlanningError as original:
        if str(original)not in ELIGIBLE or detail['approved']or servo.env.steps or servo.log or servo.done:
            raise
        try:plan=pending.result()
        except PlanningError:raise original
        witness=detail['recovery']=dict(original=str(original),admitted=False,contact=False)
        try:
            goal,n,front,box=prepare(o,plan,witness)
        except PlanningError as reject:
            witness['declined']=str(reject)
            raise original
        witness['admitted']=True
        yaw=math.atan2(n[1],n[0])
        try:
            geom.move(servo,SimpleNamespace(inward=n,yaw=yaw),goal,1.,'uncover',72,0.)
        finally:
            if servo.env.steps:
                view=servo.env.observe()
                witness['observed_step']=servo.env.steps
        if servo.done:return
        hand=servo.env.proprio()['right']
        need(np.linalg.norm(hand.xyz-goal)<=.011 and hand.opening>=.8,'view move missed')
        rail=checked(o,view,plan,n,front,box,witness)
        witness['contact']=True
        geom.preapproach(servo,rail)
        if not servo.done:
            need(servo.env.proprio()['right'].opening>=.8,'hand not open after prealignment')
            geom.pull_drawer(servo,rail,approached=True)


_ALLOWED=('missing local fascia','incomplete vertical backing')

def inspect_revealed(o,info,hand_now):
    """First apply the frozen detector. Only its two sparse backing refusals qualify."""
    try:return primary.inspect(o,info)
    except PlanningError as e:
        if str(e)not in _ALLOWED:raise
        refused=str(e)
    info['backing_review']={'cause':refused}
    try:return _fit(o,info,hand_now)
    except PlanningError:raise
    except (ArithmeticError,IndexError,ValueError,TypeError,AttributeError,np.linalg.LinAlgError,cv2.error)as exc:
        raise PlanningError('invalid backing observation')from exc

def _support(u,d,z,v,mid,width,height,plane,sign):
    # Keep the original two vertical bands. Only extend along the rod.
    rel=(z-height)*sign
    window=v&(abs(u-mid)<min(.12,width))&(rel>.018)&(rel<.060)
    area=window&(abs(d-plane)<.004)
    # Reject a second plane, seam or protrusion beside the proposed finger path.
    need(area.sum()>=16 and not (window&~area).any(),'conflicting or missing local plane')
    tight=area&(abs(u-mid)<.5*width)
    need(tight.sum()>=8 and np.ptp(u[tight])>=.5*width,'no local half-span')
    n,labels,stats,_=cv2.connectedComponentsWithStats(area.astype('uint8'))
    connected=[idx for idx in range(1,n)if stats[idx,4]>=16]
    need(len(connected)==1,'nonunique or disconnected backing')
    good=labels==connected[0]
    need((tight&good).sum()==tight.sum()and np.ptp(u[good])>=.75*width and
         np.ptp(z[good])>=.008 and np.ptp(d[good])<.002,'unstable backing')
    return good

def _fit(o,info,hand_now):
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
    need(residual<.001 and np.ptp(np.quantile(z[m],[.03,.97]))<.035,'insufficient cylindrical support')
    bands=[]
    facts=info['backing_review']
    for sign,label in [(-1,'below'),(1,'above')]:
        end=m&((u-mid)*sign>width*.32)
        need(end.sum()>=3 and np.median(abs(z[end]-height))<.014,'unbalanced bar')
        support=_support(u,d,z,v,mid,width,height,plane,sign)
        bands.append(support)
        facts[label]=dict(local=int((support&(abs(u-mid)<width*.5)).sum()),connected=int(support.sum()),
                         depth_range_m=float(np.ptp(d[support])),tangent_span_m=float(np.ptp(u[support])),
                         median_m=float(np.median(d[support])))
    levels=[float(np.median(d[q]))for q in bands]
    backing=float(np.mean(levels))
    need(abs(levels[0]-levels[1])<.002 and abs(backing-plane)<.004,'inconsistent flanking planes')
    need(.016<backing-distance<.08 and backing-distance>radius+.004,'insufficient finger clearance')
    # Use the midpoint unless reach requires a small displacement along the visible spine.
    t=side_for(o.instruction)*tan
    point=hand+distance*n+mid*t
    point[2]=height
    approach=point-.12*n+.26*geom.UP
    now=np.asarray(hand_now,float)
    need(now.shape==(3,)and np.isfinite(now).all(),'invalid observed hand')
    delta=approach-now
    reach=float(np.linalg.norm(delta))
    shift=0.
    if reach>=.94:
        # Keep two position tolerances of margin inside the original .94 m reach check.
        x=float(delta@t)
        q=(.94-2*.0035)**2-float(np.linalg.norm(delta-x*t))**2
        need(q>0,'no reachable point on rail')
        shift=math.copysign(math.sqrt(q),x)-x
        need(abs(shift)<.20*width and width*.5-abs(shift)>.02,'end attachment or unreachable')
        point+=shift*t
        approach+=shift*t
    center=mid+shift
    # Both strips must straddle the actual pinch coordinate, not just the rod midpoint.
    for support in bands:
        need(float(np.min(u[support]))<center<float(np.max(u[support])) and
             (support&(abs(u-center)<.020)).sum()>=3,'no backing at contact')
    pad=m&(abs(u-center)<.010)
    need(int(pad.sum())>=8 and np.ptp(u[pad])>.012 and np.ptp(z[pad])>.005 and
         np.min(u[pad])<center-.004 and np.max(u[pad])>center+.004 and
         np.max(abs(np.hypot(d[pad]-distance,z[pad]-height)-radius))<.001,'unsupported local pinch')
    deck=valid&(abs(z-o.table_z)<.006)&(abs(u-center)<width*.6)&(abs(d-backing)<.15)
    need(deck.sum()>=16 and np.ptp(u[deck])>.5*width,'countertop not verified')
    need(max(np.linalg.norm(hand-p)for p in (point,approach))<.95 and
         np.linalg.norm(approach-now)<.94,'handle out of reach')
    facts.update(shift_m=float(shift),pad_pixels=int(pad.sum()),pad_span_m=float(np.ptp(u[pad])),
                 travel_unshifted_m=reach,travel_m=float(np.linalg.norm(approach-now)),deck=int(deck.sum()))
    info.update(point=point.tolist(),projection=float(backing-distance+radius),visible=int(m.sum()),backing_m=backing)
    return geom.Rail(point,n,math.atan2(n[1],n[0])-math.pi/2,float(2*radius),float(backing-distance+radius)),m
