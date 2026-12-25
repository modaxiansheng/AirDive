"""Two-hand lift: a second reading of the pot or roller and a second choice of path, used only after the installed program has refused.

  import lift6; lift6.install()        # after compose559 and dual743 are importable, before the first episode

What it changes
  * handles   The base wants one image region that is the pot alone, lying inside the model box, with handles lower than the lid.
              Here the pot is the largest filled disc seen from above and the handles are the two opposite bars outside of it. Things that
              touch the pot in the image do not matter, and no model box is needed.
  * roller    A bar whose far end leaves the picture is gripped twice inside the part that is seen.
  * path      The base asks for an upright wrist and for both half turns of the gripper. Here the half turn that the adapter really commands
              is tested, with less sideways arc and with the wrist inclined along the bar, so that the jaw line stays level.
Everything that the base accepts is left to the base: same grips, same waypoints, same commands.
Inputs: RGB-D, calibration, hand state, instruction. Constants are metres."""
from unittest.mock import patch
import numpy as np
import cv2
from airdive.geometry import crop
from airdive.planner import PlanningError
import paired
CELL=.004
NOTES=[]
def need(ok,why):
    if not ok:raise PlanningError(why)

# ------------------------------------------------------------------------------------------------ pot
def discs(cloud,good,table,low=.040,high=.20):
    """Filled discs seen from above: (centre, radius). The lid closes the pot, so its top view has no hole."""
    z=cloud[...,2]-table;use=good&(z>low)&(z<high);p=cloud[use][:,:2]
    if len(p)<200:return[]
    o=p.min(0)-.03;n=np.ceil((p.max(0)+.03-o)/CELL).astype(int)
    if n.max()>600:return[]
    grid=np.zeros(n,'uint8');k=((p-o)/CELL).astype(int);grid[k[:,0],k[:,1]]=1
    grid=cv2.morphologyEx(grid,cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
    # What stands on the lid hides a patch behind it from the camera: fill holes that are closed all around.
    flood=np.pad(grid,1);cv2.floodFill(flood,None,(0,0),2);grid=(flood[1:-1,1:-1]!=2).astype('uint8')
    d=cv2.distanceTransform(grid,cv2.DIST_L2,5)*CELL;out=[]
    while len(out)<6:
        i=np.unravel_index(d.argmax(),d.shape);r=float(d[i])
        if r<.055:break
        c=o+(np.array(i)+.5)*CELL
        # The centre of the inscribed circle has a flat maximum: use the mean of the near-best cells around it.
        near=np.argwhere(d>r-.0035);near=near[np.linalg.norm(near-np.array(i),axis=1)*CELL<.03];c=o+(near.mean(0)+.5)*CELL
        out.append((c,r));xx,yy=np.indices(d.shape);d[np.hypot(xx-i[0],yy-i[1])*CELL<1.2*r]=0
    return out
def handles(obs):
    cloud,good=crop(obs.camera,(0,0,1000,1000));z=cloud[...,2]-obs.table_z;found=[];why=[]
    for c,r in discs(cloud,good,obs.table_z):
        if not .055<r<.130:why.append('radius');continue
        rel=cloud[...,:2]-c;rho=np.linalg.norm(rel,axis=2)
        body=good&(rho<.8*r)&(z>.02)
        if body.sum()<80:why.append('body');continue
        top=float(np.quantile(z[body],.5))
        if not .055<top<.22:why.append('height');continue
        # Bars stand clear of the wall, above the table and not above the lid knob.
        ring=good&(rho>r+.010)&(rho<r+.075)&(z>.034)&(z<top+.03)
        pts=cloud[ring];ang=np.arctan2(*(pts[:,:2]-c).T[::-1]);best=[]
        for a0 in np.deg2rad(np.arange(-50,51,2)):                         # direction from the left bar to the right bar
            t=np.array([np.cos(a0),np.sin(a0)]);pair=[]
            for s in(-1,1):
                along=s*((pts[:,:2]-c)@t);side=(pts[:,:2]-c)@np.array([-t[1],t[0]])
                g=(along>0)&(abs(side)<.045)
                if g.sum()<10:break
                far=np.quantile(along[g],.97);bar=g&(along>far-.010)&(along<far+.004)
                if bar.sum()<8:break
                w=np.quantile(side[bar],[.04,.96]);h=pts[bar,2]
                if np.ptp(w)<.022 or np.ptp(np.quantile(h,[.05,.95]))>.030 or abs(w.mean())>.012:break
                pair.append((np.r_[c+s*t*np.median(along[bar])+np.array([-t[1],t[0]])*w.mean(),np.median(h)-.003],float(np.ptp(w)),float(np.ptp(np.quantile(along[bar],[.1,.9]))),bar))
            if len(pair)==2:best.append((sum(p[2]for p in pair)+.15*sum(abs(((p[0][:2]-c)@np.array([-t[1],t[0]])))for p in pair),pair))
        if not best:why.append('no opposite bars');continue
        pair=min(best,key=lambda b:b[0])[1];p,q=pair[0][0],pair[1][0]
        reach=[np.linalg.norm(v[:2]-c)for v in(p,q)]
        if abs(p[2]-q[2])>.012 or abs(reach[0]-reach[1])>.02 or p[0]+.092>q[0]or not .118<=np.linalg.norm(p-q)<.4:why.append('bars differ');continue
        t=(q-p)[:2]/np.linalg.norm((q-p)[:2])
        own=good&(z>.003)&(z<top+.06)&((rho<r+.012)|((rho<max(reach)+.012)&(abs(rel@np.array([-t[1],t[0]]))<.05)))
        others=cloud[good&~own&(z>.015)]
        if any(np.any((np.linalg.norm(others[:,:2]-e[:2],axis=1)<.05)&(others[:,2]>e[2]-.018))for e in(p,q)):why.append('no room for the jaws');continue
        cap=float(np.quantile(cloud[own][:,2],.995))
        found.append(paired.Grips(p,q,float(np.arctan2(t[1],t[0])+np.pi/2),.51,max(max(p[2],q[2])+.07,cap+.07),.115,own))
    need(len(found)==1,'no unique pot with two opposite handles: '+(', '.join(why)if not found else str(len(found))))
    return found[0]

# --------------------------------------------------------------------------------------------- roller
def shaft(obs):
    """A long thin bar on the table. One end may lie outside of the picture, then only the seen part is used."""
    cloud,good=crop(obs.camera,(0,0,1000,1000));z=cloud[...,2]-obs.table_z;use=good&(z>.003)&(z<.080);H,W=use.shape
    n,lab,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(use.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8')),8);out=[]
    for k in range(1,n):
        x,y,w,h,count=map(int,st[k])
        if count<80:continue
        m=use&(lab==k);p=cloud[m];c=p[:,:2].mean(0);t=np.linalg.eigh(np.cov(p[:,:2].T))[1][:,1];t=t if t[0]>0 else-t
        if t[0]<.53 or len(p)<80:continue
        nrm=np.array([-t[1],t[0]]);a=(p[:,:2]-c)@t;b=(p[:,:2]-c)@nrm;lo,hi=np.quantile(a,[.005,.995]);span=hi-lo
        if not(.155<span<.40 and .011<np.ptp(np.quantile(b,[.02,.98]))<.053)or span<4*np.ptp(np.quantile(b,[.02,.98])):continue
        v,u=np.nonzero(m);edge=(u<2)|(v<2)|(u>=W-2)|(v>=H-2);cut=[bool((edge&(a<lo+.02)).any()),bool((edge&(a>hi-.02)).any())]
        if all(cut):continue
        if np.std(p[:,2][abs(a)<span])>.02:continue
        # A cut end is gripped where the bar is still seen over the full jaw depth of 22 mm plus 8 mm; a free end as in the base.
        s=[lo+(.030 if cut[0]else.16*span),hi-(.030 if cut[1]else.16*span)];ends=[]
        for v0 in s:
            g=abs(a-v0)<.011
            if g.sum()<12:break
            top=float(np.quantile(p[g,2],.94)-obs.table_z);w=np.quantile(b[g],[.035,.965])
            if not .012<top<.065 or not .009<np.ptp(w)<.052:break
            ends.append((np.r_[c+t*v0+nrm*w.mean(),obs.table_z+max(.0105,top*.52)],top,float(np.ptp(w))))
        if len(ends)<2 or abs(ends[0][1]-ends[1][1])>.010 or abs(ends[0][2]-ends[1][2])>.012:continue      # a tapering tool is not a roller
        l,r=ends[0][0],ends[1][0]
        if l[0]+.092>r[0]or np.linalg.norm(r-l)<.118:continue
        near=cloud[good&~m&(z>.015)]
        if any(np.any((np.linalg.norm(near[:,:2]-e[:2],axis=1)<.05)&(near[:,2]>e[2]-.018))for e in(l,r)):continue
        cap=float(np.quantile(p[:,2],.995));out.append(paired.Grips(l,r,float(np.arctan2(t[1],t[0])),1.,max(l[2],r[2],cap)+.07,.115,m))
    need(len(out)==1,'no unique bar for two hands: '+str(len(out)));return out[0]

# ---------------------------------------------------------------------------------------------- path
LEANS=(0.,.27,.54)
_lean={}
def waypoints(obs,fit,arc,rise):
    """Same phases as the base path. arc scales the sideways travel towards the shoulders (1 = base)."""
    src=np.array([fit.left,fit.right]);stage=src.copy();stage[:,2]=fit.clearance
    start=np.stack([obs.arms[h].xyz for h in paired.HANDS]);d=start.mean(0)-src.mean(0);d[2]=0.
    toward=arc*d/max(.12,float(np.linalg.norm(d)))*min(1.,np.linalg.norm(d)/.16);travel=lambda h:min(.084,.96*max(0.,h-.016))*toward
    stage=stage+travel(min(stage[:,2]-src[:,2]));n=max(1,int(np.ceil(np.max(np.linalg.norm(stage-start,axis=1))/.132)))
    seq=[('approach',start+(stage-start)*j/n,fit.width)for j in range(1,n+1)];above=src+[0,0,.016]
    if np.linalg.norm(above-stage,axis=1).max()>.054:seq.append(('settle',.5*(stage+above),fit.width))
    seq+=[('settle',above,fit.width),('lower',src,fit.width),('grasp',src,0.)]
    return seq+[('lift',src+[0,0,z]+travel(z),0.)for z in(.016,.042,.078,.115)if z<=rise]
def arrive(hand,seq,i,yaw):
    """(lean, azimuth, gap) with the smallest inclination that reaches every waypoint in the half turn the adapter commands."""
    import relook
    from reach.kin import attitude
    r=relook.robot();P=np.array([p[i]for _,p,_ in seq]);home=r.hands[hand].frames(np.zeros((1,6)))[1][0,-1]
    half=int(np.trace(attitude(yaw+np.pi).T@home)>np.trace(attitude(yaw).T@home))
    for lean in LEANS:
        # Inclined along the bar only: the line between the jaws stays level.
        for az in((0.,)if not lean else(yaw,yaw+np.pi)if np.sin(yaw)*1.>=0 else(yaw+np.pi,yaw)):
            ok,gap,_=r.feasible(hand,P,yaw,lean,az,margin=.002);good=ok[:,half]
            one=good.all(0)                                              # one arm configuration for the whole motion
            if one.any():return lean,float(az),float(np.where(one,gap[:,half].min(0),-1).max())
    return None
def path(obs,fit,geom,detail):
    _lean.clear()
    try:return _base['path'](obs,fit,geom,detail)
    except PlanningError as error:
        if not str(error).startswith('unreachable'):raise
        first=error
    for rise in(.115,.078):
        for arc in(1.,.5,0.):
            seq=waypoints(obs,fit,arc,rise)
            if any(not(p[0,0]+.09<p[1,0]and np.linalg.norm(p[1]-p[0])>.115)for _,p,_ in seq):continue
            pick=[arrive(h,seq,i,fit.yaw)for i,h in enumerate(paired.HANDS)]
            if None in pick:continue
            clear(obs,fit,seq)
            _lean.update({h:p[:2]for h,p in zip(paired.HANDS,pick)})
            note=dict(refused_first=str(first),arc=arc,rise=rise,lean={h:p[0]for h,p in zip(paired.HANDS,pick)});detail['lift6']=note;NOTES.append(note)
            return seq,min(p[2]for p in pick)
    raise first
def clear(obs,fit,seq):
    """The clearance test of the base path on other waypoints: run the base function with an arm model that accepts and take its verdict."""
    cloud,valid=crop(obs.camera,(0,0,1000,1000));other=cloud[valid&~fit.observed&(cloud[...,2]>obs.table_z+.010)]
    if any(len(paired.self_view.near(other,a.xyz))for a in obs.arms.values()):
        (_,other),_=paired.self_view.remove(obs,(None,other),paired.calibration(),strict=True)
    prev=np.stack([obs.arms[h].xyz for h in paired.HANDS])
    for phase,pair,_ in seq:
        for a,b in zip(prev,pair):
            d=b[:2]-a[:2];f=np.clip((other[:,:2]-a[:2])@d/max(1e-10,d@d),0,1);way=a+(b-a)*f[:,None]
            need(not np.any((np.linalg.norm(other[:,:2]-way[:,:2],axis=1)<.055)&(other[:,2]>way[:,2]-.014)),'obstructed hand path')
        prev=pair

# ------------------------------------------------------------------------------------------- install
_base={}
_yield=[False]
def candidate(frame,kind,box):
    # Once dual743 has taken over it calls this function for every region; those calls must stay the base function.
    if _yield[0]:return _base['candidate'](frame,kind,box)
    try:return _base['candidate'](frame,kind,box)
    except PlanningError as error:first=error
    try:
        if str(first)=='truncated visual source':
            # dual743 has its own second reading for this refusal. When it succeeds, it stays in charge.
            import dual743,os
            if 'RTROOT'not in os.environ:os.environ['RTROOT']=os.environ['ROBOTWIN_ROOT']
            try:own=dual743.shaft_options(frame,_base['candidate'],[])if kind=='shaft'else dual743.locate(frame,dual743.pads())[0]
            except PlanningError:own=[]
            if len(own)==1:_yield[0]=True;raise first
        out=shaft(frame)if kind=='shaft'else handles(frame)
    except PlanningError as error:
        NOTES.append(dict(kind=kind,refused_first=str(first),refused=str(error)));raise first
    NOTES.append(dict(kind=kind,refused_first=str(first),left=out.left.round(4).tolist(),right=out.right.round(4).tolist(),yaw=round(out.yaw,3)))
    return out
def install():
    if _base:return
    _base.update(candidate=paired.candidate,path=paired.path,Target=paired.Target,execute=paired.execute)
    def target(arm,xyz,opening,yaw):
        if not _lean.get(arm,(0.,))[0]:return _base['Target'](arm,xyz,opening,yaw)
        return paired.twin.Reach(arm,xyz,opening,yaw,*_lean[arm])
    def execute(frame,servo,detail,box):
        NOTES.clear();_lean.clear();_yield[0]=False
        try:return _base['execute'](frame,servo,detail,box)
        finally:
            if NOTES:detail['lift6_notes']=list(NOTES)
            _lean.clear();_yield[0]=False
    paired.candidate,paired.path,paired.Target,paired.execute=candidate,path,target,execute
