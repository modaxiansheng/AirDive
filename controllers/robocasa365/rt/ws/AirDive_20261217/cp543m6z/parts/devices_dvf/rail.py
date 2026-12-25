"""Calibrated range-only paired handles on a planar overhead cabinet."""
import numpy as np
from depth import cloud,hand
def fit(v,r):
    C=cloud(v)
    if not np.isfinite(C).all():return None
    x,y,z=C.transpose(2,0,1)
    wall=(x>.31)&(x<.64)&(abs(y)<.44)&(z>1.39)&(z<1.79)
    cnt,b=np.histogram(x[wall],np.arange(.310,.64,.003))
    if cnt.max()<1400:return None
    w=b[cnt.argmax()]+.0015
    face=wall&(abs(x-w)<.004)
    if np.ptp(y[face])<.41 or np.ptp(z[face])<.175:return None
    door=float(np.median(x[face]))
    a=wall&(x>door-.077)&(x<door-.013)&(z>1.47)&(abs(y)<.361)
    p=C[a]
    r.update(plane=door,area=len(p))
    if not 64<=len(p)<=1700:return None
    p=p[p[:,1].argsort()]
    rails=[]
    for q in np.split(p,np.flatnonzero(np.diff(p[:,1])>.013)+1):
        if len(q)<27:continue
        lo,hi=np.percentile(q,[2,98],axis=0)
        levels=np.unique(np.floor(q[:,2]/.014))
        if not(.100<hi[2]-lo[2]<.33 and .007<hi[1]-lo[1]<.051 and len(levels)>=8 and max(np.diff(levels))<=2):continue
        mid=lo[2]+(hi[2]-lo[2])*.38
        active=q[abs(q[:,2]-mid)<.029]
        if len(active)<16:continue
        low,high=np.percentile(active,[.7,99.3],axis=0)
        r0=float(np.median(active[:,0]));gap=door-r0
        if not (.014<gap<.065 and .006<high[1]-low[1]<.034 and high[0]-low[0]<.018):continue
        rails.append(dict(x=r0,y=float((low[1]+high[1])*.5),z=float(mid),span=hi[2]-lo[2],width=high[1]-low[1],gap=gap,
                             target_x=min(door-.013,r0+.021),n=len(active)))
    r['rails']=rails
    if len(rails)!=2:return None
    right,left=rails
    if not .073<left['y']-right['y']<.163 or abs(left['x']-right['x'])>.014 or abs(left['z']-right['z'])>.034:return None
    return corridor(v,r,left,right)

def one(v,r):
    """Infer the swing side from the near edge of the observed front, not a room label."""
    fit(v,r)
    if len(r.get('rails',()))!=1:return
    h=r['rails'][0]
    x,y,z=cloud(v).transpose(2,0,1)
    d=r['plane']
    edges=r['edges']=[]
    for sign in (-1.,1.):
        u=(y-h['y'])*sign
        bounds=[]
        for low in (1.490,1.552,1.614):
            band=(z>low)&(z<low+.060)
            face=band&(abs(x-d)<.006)&(u>-.088)&(u<.458)
            if face.sum()<130:break
            near,far=np.quantile(u[face],[.005,.95])
            if not (-.073<near<-.028 and far>.31):break
            outside=band&(u>near-.063)&(u<near-.014)
            if outside.sum()<65 or np.quantile(x[outside],.05)<d+.032:break
            bounds.append(h['y']+sign*near)
        if len(bounds)==3 and np.ptp(bounds)<.005:
            edges.append(dict(sign=sign,edge_y=float(np.median(bounds)),bands=bounds))
    if not edges:
        extra=seam(v,r,h)
        if extra is not None:edges.append(extra)
    if len(edges)!=1:return
    return corridor(v,r,h,edges[0])

def corridor(v,r,left,right):
    C=cloud(v)
    x,y,z=C.transpose(2,0,1)
    a=left
    corridor=(x>.249)&(x<min(a['x']-.035,.367))&(abs(y-a['y'])<.135)&(z>1.236)&(z<a['z']+.093)
    # Exclude only points inside our own measured jaw envelope.
    from scipy.spatial.transform import Rotation as R
    tool=(R.from_quat(v['rot'])*R.from_euler('z',-np.pi/2)).as_matrix()
    f=(C[corridor]-hand(v))@tool
    gap=.04*v['opening']
    self_tip=(np.abs(f[:,0])>=gap-.002)&(np.abs(f[:,0])<=gap+.0275)&(abs(f[:,1])<.0106)&(f[:,2]>=-.0446)&(f[:,2]<=.0093)
    r['overlap']=len(f);r['outside']=int((~self_tip).sum())
    corridor[corridor]=~self_tip
    r['near']=int(corridor.sum())
    if corridor.sum()>0:return None
    return left,right

def confirm_stems(before,v,r):
    """Project a broadside observation into the shifted view to separate trim from handles."""
    import inside
    if 'plane' not in r or len(r.get('rails',[]))<=2:return
    plane=r['plane']
    points,b,U=inside.project(before,v)
    if not .02<b[0]<.144 or abs(b[1])>.14 or np.linalg.norm(U-np.eye(3))>.055:return
    C=cloud(v).reshape(-1,3)
    if not np.isfinite(points).all() or not np.isfinite(C).all():return
    def foreground(P):
        x,y,z=P.T
        return P[(z>1.442)&(z<1.76)&(abs(y)<.31)&(x>plane-.078)&(x<plane-.034)]
    first=foreground(points)
    repeat=foreground(C)
    h=first[first[:,1].argsort()]
    items=[]
    for a in np.split(h,np.where(np.diff(h[:,1])>.013)[0]+1):
        if len(a)<64:continue
        lo,hi=np.percentile(a,[1,99],axis=0)
        if not (.11<hi[2]-lo[2]<.29 and .007<hi[1]-lo[1]<.026 and hi[0]-lo[0]<.033):continue
        # Use the common straight shank below the upper screw.
        z=hi[2]-.063
        g=a[abs(a[:,2]-z)<.023]
        if not 1.498<z<1.676 or len(g)<23 or np.ptp(g[:,2])<.038 or np.ptp(g[:,0])>.014:continue
        x,y=np.median(g[:,:2],axis=0)
        match=repeat[(abs(repeat[:,0]-x)<.010)&(abs(repeat[:,1]-y)<.011)&(abs(repeat[:,2]-z)<.051)]
        if len(match)<12 or np.ptp(match[:,2])<.023:continue
        if np.linalg.norm(np.median(match[:,:2],axis=0)-[x,y])>.009:continue
        items.append(dict(x=x,y=y,z=z,width=np.ptp(g[:,1]),span=hi[2]-lo[2],gap=plane-x,
                          target_x=min(plane-.013,x+.021),n=len(g),overlap=len(match)))
    r['corroborated']=items
    if len(items)!=2:return
    right,left=items
    if not .073<left['y']-right['y']<.163:return
    if abs(left['x']-right['x'])>.010 or abs(left['z']-right['z'])>.015:return
    if any(not (.006<k['width']<.026 and .033<k['gap']<.065)for k in items):return
    return corridor(v,r,left,right)

"""Reacquire by a bounded translation if the pair is truncated or occluded by the hand."""
import numpy as np
from depth import cloud,hand,rotation
def prospect(v,out):
    rgbd=cloud(v)
    if not np.isfinite(rgbd).all():return
    x,y,z=rgbd.transpose(2,0,1)
    band=(x>.25)&(x<.62)&(abs(y)<.375)&(z>1.39)&(z<1.77)
    h,b=np.histogram(x[band],np.arange(.25,.63,.003))
    if h.max()<1400:return
    a=b[h.argmax()]+.0015
    mask=band&(abs(x-a)<.004)
    if np.ptp(y[mask])<.36 or np.ptp(z[mask])<.16:return
    wall=float(np.median(x[mask]))
    m=(x<wall-.025)&(x>wall-.075)&(z>1.46)&(z<1.74)&(abs(y)<.315)
    bars=[];p=rgbd[m]
    if len(p)<115:return
    p=p[p[:,1].argsort()]
    for g in np.split(p,np.flatnonzero(np.diff(p[:,1])>.013)+1):
        if len(g)<45:continue
        d=np.ptp(np.quantile(g,[.03,.97],axis=0),axis=0)
        if d[0]<.044 and .006<d[1]<.034 and .098<d[2]<.29:
            bars.append(np.median(g,axis=0))
    out.update(plane=wall,rough=bars)
    if len(bars)!=2:return
    right,left=bars
    if not .073<left[1]-right[1]<.163 or abs(right[0]-left[0])>.013 or abs(right[2]-left[2])>.036:return
    dx=wall-.417
    dy=left[1]+.089
    if not -.128<dx<-.014 or abs(dy)>.126:return
    # Withdraw straight first. Only move laterally once the base has clearance.
    guard=(x>.073)&(x<dx+.148)&(y>min(dy,0)-.36)&(y<max(dy,0)+.36)&(z>.63)&(z<1.10)
    out.update(goal=[dx,dy],near=int(guard.sum()))
    if guard.any():return
    return float(dx),float(dy)

def center(v,h,out,side=1.):
    """Far hinge estimate outside the arm volume. Slide before grasping,
    provided the locked hand and base sweep are clear in the current depth."""
    dy=h['y']+.076 if side>0 else min(-h['y']-.098,.119)
    if not .047<dy<.123:
        if side>0 and .123<=dy<.267:return across(v,h,dy,out)
        return
    from scipy.spatial.transform import Rotation
    from scipy.spatial import ConvexHull
    import roll
    c=cloud(v)
    if not np.isfinite(c).all():return
    x,y,z=c.transpose(2,0,1)
    y=y*side
    lateral=(x>-.39)&(x<.149)&(y>.153)&(y<.72)&(z>.65)&(z<1.)
    if lateral.any():
        # Cover the 410 mm lateral veto that will be checked again
        # before the loaded swing. Leave 12 mm for settling and drift.
        side_space=float(y[lateral].min())-.422
        if side_space<dy:
            out['capped_by_wall']=side_space
            if side_space<.036:return
            dy=side_space
    wall=(x>.073)&(x<.148)&(y>-.36)&(y<dy+.36)&(z>.63)&(z<1.10)
    path=(x>.090)&(x<.306)&(y>-.04)&(y<dy+.132)&(z>1.198)&(z<1.397)
    R=(Rotation.from_quat(v['rot'])*Rotation.from_euler('z',-np.pi/2)).as_matrix()
    p=(c[path]-hand(v))@R
    M=ConvexHull(np.vstack(roll.tool())).equations
    palm=(p@M[:,:3].T+M[:,3]).max(1)<.012
    grip=float(.04*v['opening'])
    tip=(abs(p[:,0])>=grip-.002)&(abs(p[:,0])<=grip+.0275)&(abs(p[:,1])<.0106)&(p[:,2]>=-.0446)&(p[:,2]<=.0093)
    out.update(lateral=dy*side,base_clutter=int(wall.sum()),tool_clutter=int((~(palm|tip)).sum()))
    if wall.any() or not np.all(palm|tip):return
    return 0.,float(dy*side)

def stand_back(v,sign,plane,log):
    """Check the visible side sweep before adjusting a close frontal stance.
    Use the same mobilization veto again on the panel and the shifted view."""
    c=cloud(v)
    if not np.isfinite(c).all():return
    x,y,z=c.transpose(2,0,1)
    near=(z>.65)&(z<1.0)&(x<.149)&(x>-.39)&(sign*y>-.25)&(sign*y<.72)
    stop=near&((x>.083)|(abs(y)>.153))&(abs(y)<.41)
    if not stop.any():return
    retreat=0.425-plane
    if not .018<retreat<.080:return
    guard=(z>.63)&(z<1.10)&(x>-.39)&(x<.158-retreat)&(abs(y)<.41)&((x>.073)|(abs(y)>.148))
    log.update(prior_block=int(stop.sum()),rear_guard=int(guard.sum()),retreat=retreat)
    if guard.any():return
    return -float(retreat),0.

def reacquire(v,send,grab,out,delta=None):
    if delta is None:delta=prospect(v,out)
    if delta is None:return
    dx,dy=delta
    p=hand(v)
    if not (.219<p[0]<.276 and abs(p[1])<.065 and 1.22<p[2]<1.35):return
    ref=rotation(v['quat']);s=v
    for leg,goal in [('back',np.r_[dx,0.,0.]),('across',np.r_[dx,dy,0.])]:
        if leg=='back' and dx==0:continue
        stop=0
        for j in range(42 if leg=='across' and abs(dy)>.122 else 29):
            motion=(s['base']-v['base'])@ref
            residual=goal-motion
            if np.linalg.norm(residual)<.007 or stop:velocity=np.zeros(2);stop+=1
            else:velocity=residual[:2]/max(.049,np.linalg.norm(residual)/.52)
            cmd={'action.end_effector_position':np.zeros(3),'action.end_effector_rotation':np.zeros(3),
                 'action.gripper_close':np.ones(1),'action.control_mode':np.ones(1),'action.base_motion':np.r_[velocity,0.,0.]}
            terminal,s=send(cmd,'refine '+leg)
            shift=(s['base']-v['base'])@ref
            out[leg]=dict(shift=shift,n=j+1)
            if terminal or shift[0]<dx-.023 or shift[0]>.012 or not min(dy,0)-.018<shift[1]<max(dy,0)+.018:return
            if np.linalg.norm(rotation(s['quat'])-ref)>.055 or abs(shift[2])>.014 or np.linalg.norm(hand(s)-p)>.043:return
            if stop>=3:break
        if stop<3 or np.linalg.norm(shift-goal)>.014:return
    return grab('shifted')

def framed(v,log,previous=None):
    """A clear pane can return wall depths. Infer paired border strips and
    require a single, discontinuously protruding handle at just one strip."""
    pc=cloud(v);x,y,z=pc.transpose(2,0,1)
    if not np.isfinite(pc).all():return
    wall=(x>.310)&(x<.600)&(abs(y)<.44)&(z>1.40)&(z<1.75)
    hist,b=np.histogram(x[wall],np.arange(.310,.602,.004))
    seen=[];results=[]
    for j in np.argsort(-hist):
        if hist[j]<230:break
        face=wall&(abs(x-b[j]-.002)<.0045)
        plane=float(np.median(x[face]))
        if any(abs(q-plane)<.008 for q in seen):continue
        seen.append(plane)
        if face.sum()<700 or np.ptp(y[face])<.365:continue
        active=(x<plane-.022)&(x>plane-.069)&(z>1.496)&(z<1.647)&(abs(y)<.315)
        q=pc[active];q=q[q[:,1].argsort()]
        bars=[]
        for p in np.split(q,np.flatnonzero(np.diff(q[:,1])>.009)+1):
            if len(p)<62:continue
            lo,hi=np.quantile(p,[.012,.988],axis=0)
            dx,dy,dz=hi-lo
            if dx>=.014 or not .008<dy<.029:continue
            if dz<=.133:
                # The lower end can be lost to the stationary palm after
                # re-centering. Require a separate full-height first view,
                # strong vertical overlap, and two matching border checks.
                if not previous or previous['span']<=.133 or dz<=.105:continue
                overlap=min(hi[2],previous['z']+previous['span']*.5)-max(lo[2],previous['z']-previous['span']*.5)
                if overlap<.100:continue
                log['shared_vertical_m']=overlap
            if np.max(np.diff(np.sort(p[:,2])))>.017:continue
            h=float((lo[1]+hi[1])*.5);w=float(np.quantile(p[:,0],.25))
            bars.append(dict(x=w,y=h,z=float((lo[2]+hi[2])*.5),span=dz,width=dy,gap=plane-w,
                             target_x=min(w+.021,plane-.014),n=len(p)))
        if len(bars)!=1:continue
        h=bars[0];f=face&(z>1.474)&(z<1.655)
        for sign in [-1.,1.]:
            u=sign*(y-h['y'])
            estimates=[]
            for low in (1.483,1.539,1.595):
                patch=f&(z>low)&(z<low+.056)&(u>-.082)&(u<.49)
                out=patch&(u<-.013);far=patch&(u>.316)
                if out.sum()<9 or far.sum()<16:break
                a=float(np.quantile(u[out],.03));b2=float(np.quantile(u[far],.96))
                if not (-.069<a<-.027 and .337<b2<.484):break
                estimates.append([a,b2])
            if len(estimates)!=3 or np.max(np.ptp(estimates,axis=0))>.012:continue
            side=dict(sign=sign,edge_y=h['y']+sign*np.mean(estimates,axis=0)[0],bands=estimates)
            # A nearby appliance can overlap an open finger long before
            # the arm reaches the stem. Do not pass such a path as clear.
            channel=(x>.237)&(x<h['target_x']+.012)&(abs(y-h['y'])<.077)&(abs(y-h['y'])>.018)&(abs(z-h['z'])<.053)
            inset=(u>.079)&(u<.277)&(z>1.49)&(z<1.65)&(x>plane+.11)
            log.update(frame_plane=plane,stem=h,border=side,blocked=int(channel.sum()),glass=int(inset.sum()))
            if inset.sum()<94 or channel.any():continue
            results.append((h,side,plane))
    if len(results)!=1:return
    h,edge,d=results[0]
    log['plane']=d
    return corridor(v,log,h,edge)

def across(v,h,dy,out,receding=False):
    # A pair entirely to one side can force the later swing outside the
    # work envelope. Check a straight retreat before checking side motion.
    from scipy.spatial.transform import Rotation as R
    from scipy.spatial import ConvexHull
    import roll
    dx=min(h['x']+h['gap']-.415,0.)
    if dx<-.081 or not .123<=dy<.267:return
    p=cloud(v)
    if not np.isfinite(p).all():return
    x,y,z=p.transpose(2,0,1)
    base=(z>.63)&(z<1.10)&(x>-.39)&(x<.149+dx)&(y>-.368)&(y<dy+.422)&((x>.073)|(abs(y)>.148))
    if receding:
        # A pure translation away from a side wall. The occupied strip
        # must stay outside the unloaded body by at least 65 mm throughout,
        # and outside the entire 422 mm loaded envelope at the new pose.
        if dx!=0. or not base.any():return
        closest=float(np.max(y[base]))
        out['opposite_wall']=closest
        if closest>=-.218 or closest-dy>=-.435:return
        base=base&(y>-.218)
    path=(x>.090+dx)&(x<.306)&(y>-.04)&(y<dy+.132)&(z>1.198)&(z<1.397)
    rot=(R.from_quat(v['rot'])*R.from_euler('z',-np.pi/2)).as_matrix()
    eq=ConvexHull(np.vstack(roll.tool())).equations
    t=(p[path]-hand(v))@rot;grip=.04*v['opening']
    palm=(t@eq[:,:3].T+eq[:,3]).max(1)<.012
    pt=(abs(t[:,0])>=grip-.002)&(abs(t[:,0])<=grip+.0275)&(abs(t[:,1])<.0106)&(t[:,2]>=-.0446)&(t[:,2]<=.0093)
    out.update(retreat=dx,lateral=dy,base_clutter=int(base.sum()),tool_clutter=int((~(palm|pt)).sum()))
    if base.any() or not (palm|pt).all():return
    return float(dx),float(dy)

def seam(v,r,h):
    """Separate two nearly co-planar doors at a co-located dark depth notch.

    Only a unique rail and a narrow, nearly vertical and continuous
    discontinuity can qualify. Require the front plane on both sides.
    """
    x,y,z=cloud(v).transpose(2,0,1)
    d=r['plane'];g=np.mean(v['rgb'],axis=2)
    rel=y-h['y']
    candidate=((abs(z-h['z'])<.17)&(abs(rel)>.026)&(abs(rel)<.074)&(x>d+.005)&(x<d+.13))
    candidate[:,:3]=False;candidate[:,-3:]=False
    for offset in (-3,-2,2,3):
        candidate&=(abs(np.roll(x,offset,1)-d)<.0023)&(np.roll(g,offset,1)>g*1.20+2.)
    if candidate.sum()<20:return
    ys=y[candidate];zs=z[candidate]
    if np.ptp(ys)>.003 or np.ptp(zs)<.074:return
    zsort=np.sort(zs)
    cuts=np.where(np.diff(zsort)>.011)[0]+1
    if cuts.size:
        # A narrow seam can fall between pixels. In this case require
        # three disjoint stretches with consistent depth and support.
        strips=np.split(zsort,cuts)
        good=[v for v in strips if len(v)>=6 and np.ptp(v)>.015]
        if len(good)<3 or sum(map(len,good))<.90*len(zsort):return
        if good[-1][-1]-good[0][0]<.17 or np.ptp(ys)>.0015:return
        r['repeated_strips']=[[float(v[0]),float(v[-1])]for v in good]
    sign=-float(np.sign(np.median(ys)-h['y']))
    far=(abs(x-d)<.004)&(abs(z-h['z'])<.14)&(rel*sign>.285)&(rel*sign<.47)
    if far.sum()<100 or np.ptp(z[far])<.103:return
    x0=float(np.median(ys))
    r['notch']=dict(plane=d,y=x0,count=len(ys),dy=float(np.ptp(ys)),dz=float(np.ptp(zs)),side=sign)
    return dict(sign=sign,edge_y=x0,bands=[float(np.min(zs)),float(np.max(zs))])

def clipped(first,before,v,r):
    """The arm hides the lower end of one handle after a sideways shift. Two bars standing where the first view puts them are
    that same pair; the height then comes from the first, complete view."""
    import inside
    if len(r.get('rails',[]))!=2:return
    p,b,U=inside.project(v,before);out=[]
    for a,m in zip(sorted(first,key=lambda q:q['y']),sorted(r['rails'],key=lambda q:q['y'])):
        d=np.r_[m['x'],m['y'],m['z']]@U+b-np.r_[a['x'],a['y'],a['z']]
        if np.linalg.norm(d[:2])>.010 or abs(d[2])>.075 or m['span']>a['span']+.02:return
        out.append(dict(m,z=float(m['z']-d[2]),clipped=float(d[2])))
    right,left=out;r['clipped']=[q['clipped']for q in out]
    if abs(left['clipped'])>.012:return
    return corridor(v,r,left,right)
