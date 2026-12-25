"""Conservative wrist-inspection proposals when contrast hides the panel.
Do not assign a START key from these proposals; only measure its legends.
"""
import numpy as np,cv2
from depth import cloud
def panels(c,rgb):
    x,y,z=c.transpose(2,0,1)
    region=(z>1.275)&(z<1.85)&(x>.255)&(x<.66)&(abs(y)<.55)
    h=np.arange(.25,.66,.002)
    count,_=np.histogram(x[region],bins=h)
    tested=[]
    for idx in np.argsort(-count):
        if count[idx]<420:return
        center=h[idx]+.001
        if any(abs(u-center)<.004 for u in tested):continue
        tested.append(center)
        flat=(abs(x-center)<.0027)&region
        mx=rgb.max(axis=2)
        m=flat&(mx<57)
        cc=cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8')))
        for j,(cx,cy,w,hg,n) in enumerate(cc[2][1:],1):
            if not (n>420 and 15<=w<78 and hg>=38 and w<hg*.82):continue
            good=m&(cc[1]==j)
            if good.sum()<.48*w*hg:continue
            pts=c[good]
            low,high=np.percentile(pts,[1,99],axis=0)
            if not (.07<high[1]-low[1]<.18 and high[2]-low[2]>.145):continue
            front=float(np.median(pts[:,0]))
            if np.median(abs(pts[:,0]-front))>.0015:continue
            # Require a handle visible along the left edge and spanning the
            # region of the suspected bottom row of controls.
            rail=(x<front-.012)&(x>front-.095)&(y>high[1]-.012)&(y<high[1]+.115)&(z>low[2])&(z<high[2])
            if rail.sum()<85 or np.ptp(z[rail])<.09:continue
            yield dict(front=front,left=float(high[1]),right=float(low[1]),bottom=float(low[2]),top=float(high[2]),pixels=int(good.sum()),shade=float(np.median(mx[good])))
def inspect(v,r):
    rgb=v['rgb'];c=cloud(v);x,y,z=c.transpose(2,0,1)
    bank=r['planes']=list(panels(c,rgb))
    if len(bank)!=1:return None,'no unique handle-panel pair'
    b=bank[0]
    level=b['bottom']
    mid=(b['left']+b['right'])/2
    u=(b['left']-y)/(b['left']-b['right'])
    fg=(abs(x-b['front'])<.0028)&(u>.055)&(u<.95)&(z>level+.013)&(z<level+.082)
    a=rgb.mean(axis=2).astype(float); contrast=a-b['shade']
    m=fg&(contrast>7)
    groups=cv2.connectedComponentsWithStats(m.astype('uint8'))
    items=[]
    for j,box in enumerate(groups[2][1:],1):
        if box[4]<4:continue
        f=groups[1]==j;V=c[f];ext=np.ptp(V,axis=0)
        if not (.005<ext[1]<.043 and ext[2]<.023):continue
        p=np.average(V,axis=0,weights=contrast[f])
        items.append(dict(x=float(p[0]),y=float(p[1]),z=float(p[2]),n=int(len(V)),w=float(ext[1])))
    r['marks']=items
    pairs=[(a,b2) for a in items for b2 in items if .03<a['y']-b2['y']<.077 and abs(a['z']-b2['z'])<.011 and a['z']<level+.055 and b2['z']<level+.055]
    if not pairs:
        return None,'missing lower legends'
    if len(pairs)>1:return None,'ambiguous lower legends'
    r['neutral_pair']=pairs[0]
    p=pairs[0][0]
    return np.array([p['x'],p['y'],p['z']]),'neutral legends'
if __name__=='__main__':
 import footprint
 for i in range(4):
    v=np.load('ad543doorv6-received/t%d.panel.npz'%i)
    d={};p,why=inspect(v,d)
    print(i,why,p)
    print(d['planes'],[(a['n'],round(a['y']*1000),round(a['z']*1000))for a in d.get('marks',[])])
    if p is not None:
        axis,angle=footprint.check(v,p,d)
        print(axis,angle,[r.get('rejection')for r in d.get('grip',[])])
def standoff(v,p,r):
    import roll
    if not (.265<p[0]<.55 and abs(p[1])<.375 and 1.30<p[2]<1.67):return None,None
    axis=np.array([1.,0.,0.]);q=cloud(v).reshape(-1,3)-p
    r['observation_only']=[]
    for deg in (45.,90.,135.):
        a=np.deg2rad(deg)
        pose=roll.pose(axis,np.pi*.3,a)
        mm=[]
        for body in roll.tool():
            for sign in (1.,-1.):
                pts=(body*[sign,sign,1.])@pose.T
                mm.append(roll.separation(q,np.vstack([pts-.155*axis,pts-.22*axis]))*1000)
        r['observation_only'].append([deg,mm])
        if min(mm)>16:
            r['choice_deg']=deg
            return axis,a
    return None,None

def typography(x):
    """Distinguish a framed two-line key from a neighboring unframed two-line legend."""
    import cv2
    if not x.shape==(27,45):return None
    # Nominal 1 mm grid. Fit the outline independently of the inner glyphs.
    bg=float(np.percentile(x,35))
    if np.percentile(x,98)-bg<22:return None
    hot=(x>bg+11).astype(np.uint8)
    regions=cv2.connectedComponentsWithStats(hot,8)[2][1:]
    frames=[(int(u),int(v),int(w),int(h))for u,v,w,h,n in regions
        if 24<=w<=36 and 13<=h<=22 and abs(2*u+w-45)<=10 and abs(2*v+h-27)<=7]
    if len(frames)>1:return None
    edge=False
    if frames:
        u,v,w,h=frames[0]
        box=hot[v:v+h,u:u+w]
        # Require evidence on all four borders, not just an unusually long word.
        if min(float(s.max(axis=axis).mean())for s,axis in [(box[:3],0),(box[-3:],0),(box[:,:3],1),(box[:,-3:],1)])<.82:return None
        crop=box[3:-3,4:-4];edge=True
    else:
        crop=hot[7:21,9:-9]
    def word(region):
        spans=[]
        for row in region:
            c=np.where(row)[0]
            if len(c)>=4:spans.append(int(c[-1]-c[0]+1))
        if len(spans)<2:return 0
        return int(np.median(spans))
    a=word(crop[:len(crop)//2]);b=word(crop[(len(crop)+1)//2:])
    if min(a,b)<5 or max(a,b)>23:return None
    return dict(edge=edge,top=a,bottom=b,frame=frames)

def legend_pair(v,w,pts,r):
    from rectify import read,mono
    if len(pts)!=2 or abs(pts[0][2]-pts[1][2])>.006 or not .032<=abs(pts[0][1]-pts[1][1])<.066:return None
    letters=r['legends']=[]
    for p in pts:
        a,uv=read(v,w,p,.022,.013,.013,.001)
        if not np.isfinite(uv).all()or np.min(uv)<2 or np.max(uv)>253 or np.max(np.ptp(a.astype(float),axis=2))>18:return None
        detail=typography(mono(a));letters.append(detail)
        if detail is None:return None
    if sum(t['edge']for t in letters)!=1:return None
    idx=int(letters[1]['edge'])
    start,off=letters[idx],letters[1-idx]
    if off['top']<1.45*off['bottom'] or start['bottom']<start['top']-2 or start['top']<9:return None
    if start['bottom']<off['bottom']*1.32 or off['top']<start['top']*1.04:return None
    return idx

def rectangle(v,w,p,log,extended=False,ink_delta=36):
    """Find the double legend flanking a clock. The divider distinguishes
    the cancel/clear pair from the longer start legend with a time increment."""
    from rectify import read,mono
    if extended:
        from rectify import bilinear as read
    img,uv=read(v,w,p,.063,.049,.050 if extended else .022,.001)
    if not np.isfinite(uv).all():return
    gray=mono(img)
    valid=(uv.min(-1)>1)&(uv.max(-1)<254)
    if valid.mean()<.78:return
    bg=float(np.percentile(gray[valid],25))
    if not 12<bg<53:return
    readings=log['box_rows']=[]
    for level in (12,14,16):
        hot=((gray>bg+level)&valid).astype('uint8')
        _,_,boxes,_=cv2.connectedComponentsWithStats(hot)
        row=[]
        for x,y,width,height,area in boxes[1:].tolist():
            if not (30<=width<=40 and 21<=height<=28 and area>=110):continue
            if not (5<y<70 if extended else 27<y<41):continue
            region=np.s_[y:y+height,x:x+width]
            if not valid[region].all() or np.ptp(img[region].astype(float),axis=2).max()>16:continue
            z=hot[region]
            if min(z[:3].max(0).mean(),z[-3:].max(0).mean(),
                   z[:,:3].max(1).mean(),z[:,-3:].max(1).mean())<.86:continue
            ink=gray[region][3:-3,5:-5].astype(float)
            mid=len(ink)//2
            letters=(ink>bg+ink_delta).sum(1)
            a=float(np.median(sorted(letters[:mid-1])[-4:]))
            b=float(np.median(sorted(letters[mid+2:])[-4:]))
            gap=float(letters[mid-1:mid+2].max())
            if min(a,b)<11:continue
            row.append((x+(width-1)/2,y+(height-1)/2,a,b,gap))
        if len(row)!=2:continue
        row.sort()
        L,R=row
        if not 53<R[0]-L[0]<74 or abs(L[1]-R[1])>2:continue
        if abs(.5*(L[0]+R[0])-63)>10:continue
        mid=int(round((L[0]+R[0])/2));j=int(round((L[1]+R[1])/2))
        # Require a single short central line, with blank space both above and below.
        centre=gray[j-7:j+8,mid-8:mid+9]>bg+32
        if centre[:3].any() or centre[-3:].any() or (centre.sum(1)>7).sum()<3:continue
        choices=[q for q in row if q[4]<4 and min(q[2:4])>=16]
        other=[q for q in row if q[4]>=14]
        if len(choices)!=1 or len(other)!=1:continue
        on,off=choices[0],other[0]
        if on[2]+on[3]<1.09*(off[2]+off[3]):continue
        readings.append(dict(level=level,on=on,off=off))
    if len(readings)<2:return
    pts=np.array([z['on'][:2]for z in readings])
    if np.ptp(pts,axis=0).max()>1.5:return
    a,b=np.median(pts,axis=0)
    return p+np.r_[0.,63-a,49-b]*.001

def boxed(v,w,p,log):
    direct=rectangle(v,w,p,log)
    if direct is not None:return direct
    # The lower row can project below the nominal wrist crop. Work
    # from the same sensor read. Require all edge levels to agree for
    # four or more contrasts. Reject all disagreement on the location.
    votes=log['wide_votes']=[]
    centers=[];full=[]
    for contrast in (26,28,30,32,34):
        audit=dict(contrast=contrast)
        u=rectangle(v,w,p,audit,True,contrast)
        votes.append(audit)
        if u is None:continue
        centers.append(u)
        if len(audit['box_rows'])==3:full.append(audit)
    if len(full)<4 or np.ptp(centers,axis=0).max()>.001:return None
    log['box_rows']=full[1]['box_rows']
    log['broad_support']=len(full)
    return np.median(centers,axis=0)

def verify_frame(v,w,p,n,angle,r,state=None):
    """Only press after confirming the complementary legends and checking the entire new path."""
    import roll
    from footprint import project
    b=r['planes'][0];proof=r['type_check']={}
    pts=[np.array([b['front'],q['y'],q['z']]) for q in r.get('neutral_pair',[])]
    idx=legend_pair(v,w,pts,proof)
    if idx is None:
        from rings import circles,select
        pts=circles(v,w,r,proof)
        idx=select(v,w,pts,proof)
    if idx is None:
        if state is None:return None
        import legend
        target=consensus(v,w,p,proof)
        if target is None or not .018<np.linalg.norm(target-p)<.052:return None
        alternatives=proof['boxed_moves']=[]
        for shift in (0.,30.,45.,55.):
            choice=angle+np.deg2rad(shift)
            extra=dict(shift=shift)
            alternatives.append(extra)
            if legend.check_turn(v,state,p,target,n,choice,extra):
                r['corrected_roll']=float(choice)
                return target
        # Only the boxed pair gives us a measured rectangle (at least
        # 30 mm wide). Stay 9 mm inside its lateral edges, toward the
        # observed gap. Never switch to the neighbouring key.
        rows=proof['box_rows']
        if len(rows)<3:return None
        sep=np.median([t['off'][0]-t['on'][0] for t in rows])
        if not 52.<abs(sep)<76.:return None
        inside=target+np.r_[0.,-.006*np.sign(sep),0.]
        for shift in (25.,-25.):
            choice=angle+np.deg2rad(shift)
            extra=dict(shift=shift,inset=inside,return_path='tilt')
            alternatives.append(extra)
            if legend.check_turn(v,state,p,inside,n,choice,extra,reverse=True):
                r['corrected_roll']=float(choice)
                r['reverse_tilt']=True
                return inside
        return None
    target=pts[idx]; delta=target-p
    if np.linalg.norm(delta)>.076 or abs(delta[0])>.001:return None
    try:axis=roll.inspect(project(v),target,n,proof,angle,extra_span=.075)
    except roll.Unverified as exc:
        proof['guard']=str(exc);return None
    if np.linalg.norm(axis-n)>.015:return None
    pc=cloud(v).reshape(-1,3)-p
    clearance=[]
    for body in roll.tool():
        for sign in (-1.,1.):
            body_s=body*[sign,sign,1]
            before=body_s@roll.pose(n,np.pi*.3,angle).T-.155*n
            retract=body_s@roll.pose(n,np.pi*.5,angle).T+delta
            clearance.extend([1000*roll.separation(pc,np.vstack([before,before+delta])),
                              1000*roll.separation(pc,np.vstack([retract-.095*n,retract-.185*n]))])
    proof['lateral_return_mm']=clearance
    if min(clearance)<8:return None
    proof['choice']=idx
    return target

def consensus(v,w,p,proof):
    """If evidence is partial, test the three remaining half-pixel grids.

    Sample phase changes the thresholded text and edges. The original
    partial detections must also agree, including all observed centers.
    No new observation and no relaxed contrast or clearance limits.
    """
    direct=boxed(v,w,p,proof)
    if direct is not None:return direct
    partial=[k for k in proof.get('wide_votes',[])if len(k.get('box_rows',[]))>=2]
    if len(partial)<2:return
    centers=[];supports=[];details=proof['subpixel']=[]
    origins=[p+np.r_[0.,u,vv]*.0005 for u,vv in [(1,0),(0,1),(1,1)]]
    for point in origins:
        info={}
        q=boxed(v,w,point,info)
        count=info.get('broad_support',0)
        details.append(dict(point=point,read=q,full=count))
        if q is not None and count>=4:
            centers.append(q);supports.append(info)
    if len(centers)<2:return
    votes=[p+np.r_[0.,63-x['on'][0],49-x['on'][1]]*.001 for item in partial for x in item['box_rows']]
    if np.ptp(centers+votes,axis=0).max()>.001:return
    proof['broad_support']=min(x['broad_support']for x in supports)
    proof['coarse_centers']=votes
    return np.median(centers,axis=0)
