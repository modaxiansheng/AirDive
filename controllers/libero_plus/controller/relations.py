"""Offline first-waypoint review only. No environment, timeouts, actions or model calls."""
from pathlib import Path
import re,sys
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'depth_probe'))
from probe import B,Observation,Camera,crop,project,unique,_support,components,ring,low_shapes,choose,preview,norm

def reference(instruction):
    """Use the relation in the source phrase, excluding the final destination."""
    s=' '.join(re.findall('[a-z]+',instruction.lower()))
    noun=re.search(r'\b(?:black|dark(?:hued|colored)?) (?:ceramic |food |round )?(?:bowl|vessel|dish|container)\b',s)
    if not noun:return None
    if re.search(r'\b(?:not|neither|except|without|instead|avoid|don t|dont)\b',s):return 'conflict'
    dest=list(re.finditer(r'\b(?:on|onto|to) (?:the )?(?:clean |flat )?(?:plate|dish)\b',s[noun.end():]))
    if not dest:return None
    src=s[noun.end():noun.end()+dest[-1].start()]
    src=re.sub(r'\b(?:container|bag|box|package) (?:of|holding) (?:baked )?(?:treats|sweets|cookies|biscuits)\b','cookie box',src)
    src=re.sub(r'\b(?:cooking range|cooking appliance|stovetop|cooktop|burner|hob)\b','stove',src)
    src=re.sub(r'\b(?:adjacent to|alongside|beside|near|close to)\b','next to',src)
    found=[]
    if re.search(r'\bbetween (?:the )?(?:plate and (?:the )?ramekin|ramekin and (?:the )?plate)\b',src):found.append('between')
    for name in ('cookie box','ramekin','stove'):
        if re.search(r'\b(?:on top of|from atop|from|atop|on) (?:the )?'+name+r'\b',src):
            found.append({'cookie box':'cookie','ramekin':'ramekin','stove':'stove'}[name])
    if re.search(r'\bnext to (?:the )?cookie box\b',src):found.append('near_cookie')
    if len(found)>1:return 'conflict'
    return found[0]if found else None

def span(x):
    a=np.sort(np.arctan2(x[:,1],x[:,0]))
    return 360-np.degrees(np.diff(np.r_[a,a[0]+2*np.pi])).max()if len(a) else 0
def parts(xyz,low,high,n):
    z=xyz[...,2]
    for ix in B._components((z>low)&(z<high),minimum=n):
        p=xyz[ix];a,b=np.quantile(p,[.01,.99],axis=0)
        yield p,(a[:2]+b[:2])*.5,sorted((b-a)[:2]),b[2]
def use_plate(scene,xyz,t):
    plates=unique(scene['plate'])
    return plates or unique([np.r_[c,h+t]for _,c,(a,b),h in parts(xyz,.002,.021,70)if .10<a<=b<.16 and a>.86*b])
def tilt_fit(near,c):
    """Independent rim height from the local upper envelope, separate from the XY hint."""
    delta=near[:,:2]-c
    d=norm(delta,axis=1)
    keep=(d>=.040)&(d<=.065)&(near[:,2]>=.065)&(near[:,2]<=.110)
    a=near[keep];u=delta[keep]
    bins=np.floor((np.arctan2(u[:,1],u[:,0])+np.pi)*18/np.pi).astype(int)%36
    pts=np.array([a[bins==k][np.argmax(a[bins==k,2])]for k in np.unique(bins)])
    if len(pts)<14:return
    for _ in range(3):
        A=np.column_stack((pts[:,:2]-c,np.ones(len(pts))))
        p=np.linalg.lstsq(A,pts[:,2],rcond=None)[0]
        ok=np.abs(A@p-pts[:,2])<=.004
        pts=pts[ok]
        if len(pts)<14:return
        if ok.all():break
    A=np.column_stack((pts[:,:2]-c,np.ones(len(pts))))
    p=np.linalg.lstsq(A,pts[:,2],rcond=None)[0]
    arc=span(pts[:,:2]-c);tilt=np.degrees(np.arctan(norm(p[:2])))
    center,r=B._circle(pts[:,:2])
    err=np.median(np.abs(norm(pts[:,:2]-center,axis=1)-r))
    if (arc<150 or tilt>25 or norm(center-c)>.015 or not .047<r<.061
        or err>.0035 or abs(A@p-pts[:,2]).max()>.004 or not .065<=p[2]<=.110):return
    return dict(c=c,plane=p,arc_deg=arc,tilt_deg=tilt,inliers=len(pts),xy_delta_mm=1000*norm(center-c),radius_mm=r*1000,median_mm=1000*err)
def by_ramekin(xyz,scene,t,proof):
    refs=unique(scene['ramekin'])
    visible=[p for p in scene['bowl'] if .065<=p[2]-t<=.110 and any(norm(p[:2]-q[:2])<=.035 for q in refs)]
    if visible:return [(v,None)for v in unique(visible)]
    # Restrict the search to elevated vessel-sized surfaces or an observed support.
    centers=[q[:2] for q in refs]
    for _,c,(a,b),h in parts(xyz,.037,.110,90):
        if .080<a<=b<.132 and .085<=h<=.110:centers.append(c)
    cues=[];found=[]
    for c in unique(centers):
        near=xyz[np.sum((xyz[:,:,:2]-c)**2,axis=2)<.065**2]
        cue=ring(near[(near[:,2]>.072)&(near[:,2]<.078),:2])
        if not cue or not cue['quality'] or not 47<cue['radius_mm']<61:continue
        center=cue['center'];cues.append(cue)
        if norm(center-c)>.035:continue
        patch=xyz[np.sum((xyz[:,:,:2]-center)**2,axis=2)<=.065**2]
        base=patch[(patch[:,2]>.034)&(patch[:,2]<.046),:2]-center
        base=base[(norm(base,axis=1)>=.03)&(norm(base,axis=1)<=.05)]
        cue.update(base_points=len(base),base_span=span(base))
        if not any(norm(center-q[:2])<=.035 for q in refs) and (len(base)<60 or span(base)<120):continue
        fit=tilt_fit(patch,center);cue['tilt']=fit
        if fit and all(norm(center-q[0][:2])>.020 for q in found):
            found.append((np.r_[center,t+fit['plane'][2]],fit))
    proof['cues']=cues
    return found
def candidate(role,xyz,s,t,p):
    if role=='ramekin':return by_ramekin(xyz,s,t,p)
    if role=='stove':
        platforms=unique([c for _,c,(a,b),h in parts(xyz,.022,.036,100)if .13<a<=b<.24])
        p['platforms']=platforms
        found=[]
        for cloud,c,(a,b),h in parts(xyz,.068,.095,60):
            fit=ring(cloud[cloud[:,2]>h-.002,:2])
            if not fit or not fit['quality'] or not 47<fit['radius_mm']<61:continue
            if sum(norm(v-fit['center'])<.09 for v in platforms)==1:
                found.append(np.r_[fit['center'],t+h])
        return [(k,None)for k in unique(found)]
    low,_,fits=low_shapes(xyz)
    p['low']=low
    box=unique(s['cookie'])
    if not box:
        box=unique([np.r_[c,t+h]for _,c,(a,b),h in parts(xyz,.009,.022,80)
                    if .040<a<.075 and .068<b<.110 and b>1.18*a])
    p['box']=box
    if role=='near_cookie':
        return [(v+[0.,0.,t],None)for v in low if .040<=v[2]<=.060 and len(box)==1 and .080<=norm(v[:2]-box[0][:2])<=.175]
    strips=[c for _,c,(a,b),h in parts(xyz,.009,.022,50)if .012<=a<=.065 and .040<=b<=.105]
    p['strips']=strips
    return [(v+[0.,0.,t],None)for v in low if .060<=v[2]<=.076 and
        (any(norm(v[:2]-q[:2])<=.055 for q in box)or any(.012<=norm(v[:2]-q)<=.06 for q in strips))]

def guard(cloud,t,origin,src,plate,waypoints,s):
    top=waypoints['approach'];down=waypoints['lower']
    if (not t+.105<=origin[2]<t+.75 or not np.isfinite([*top,*down,*origin]).all()
        or norm(top-origin)>.95 or norm(top[:2])>.56 or not .006<down[2]-t<top[2]-t<.48):return 'workspace'
    finger=src[:2]+(down[:2]-src[:2])*(.086/.046)
    for q in s['bowl']+s['ramekin']:
        if norm(q[:2]-src[:2])>.035 and norm(q[:2]-finger)<=.065:return 'finger clearance'
        if norm(q[:2]-plate[:2])<=.105:return 'plate blocked'
    delta=top[:2]-origin[:2]
    a=np.clip((cloud[:,:2]-origin[:2])@delta/max(1e-8,delta@delta),0,1)
    near=(norm(cloud[:,:2]-origin[:2]-a[:,None]*delta,axis=1)<.050)&(norm(cloud[:,:2]-origin[:2],axis=1)>.090)
    if np.count_nonzero(near&(cloud[:,2]>origin[2]+a*(top[2]-origin[2])-.055))>=5:return 'approach clearance'

def review(text,cam,origin,approach=None):
    """Return a proposal or abstention. No reading of benchmark identity or outcomes."""
    role=reference(text);r=dict(role=role)
    def stop(reason):return dict(r,decision='reject',reason=reason)
    if role is None:return dict(r,decision='pass',reason='outside')
    if role=='conflict':return stop('unsafe wording')
    if not all(np.isfinite(v).all()for v in (cam.K,cam.T,origin)) or abs(np.linalg.det(cam.K))<1e-8:return stop('uncalibrated')
    t=_support(cam);o=Observation(text,cam,{},t);s=B.locate(o)
    cloud,valid=crop(cam,(0,0,1000,1000));xyz=cloud.copy();xyz[:,:,2]-=t;xyz[~valid]=np.nan
    if role=='between':
        d=choose('pick up the black bowl between the plate and the ramekin and place it on the plate',cam,origin)
        r['depth_decision']=d['decision']
        if 'picked' not in d:return stop(d['reason'])
        options=[(d['picked'],None)];plates=d['plates'];refs=d['refs']
    else:
        if role=='ramekin':
            auxiliary=B.locate(project(o))
            for k in ('bowl','ramekin'):
                s[k]=unique(s[k]+auxiliary[k])
        options=candidate(role,xyz,s,t,r)
        plates=use_plate(s,xyz,t);refs=s['ramekin']
    r.update(plates=plates,options=[p for p,_ in options])
    if len(plates)!=1:return stop('ambiguous plate'if plates else 'missing plate')
    if len(options)!=1:return stop('ambiguous source'if options else 'missing support')
    dst=plates[0];src,fit=options[0]
    if not .11<norm(dst[:2]-src[:2])<.76:return stop('separation')
    if approach is not None:
        h=approach[2]-.105
        r['prior_delta_mm']=np.r_[1000*norm(src[:2]-approach[:2]),1000*abs(src[2]-h)]
        if norm(src[:2]-approach[:2])<=.065 and abs(src[2]-h)<=.025:
            return dict(r,decision='retain',reason='prior compatible')
    way=preview(src,dst,refs,origin)
    if fit is not None:
        predicted=fit['plane'][2]+(way['lower'][:2]-fit['c'])@fit['plane'][:2]
        if not .065<=predicted<=.110:return stop('contact height uncertain')
        src=np.r_[src[:2],t+predicted]
        way=preview(src,dst,refs,origin)
    refusal=guard(cloud[valid],t,origin,src,dst,way,s)
    if refusal:return stop(refusal)
    return dict(r,decision='proposal',reason='unique support',source=src,preview=way)
