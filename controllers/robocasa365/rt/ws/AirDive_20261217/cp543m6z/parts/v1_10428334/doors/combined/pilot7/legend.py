"""A conservative two-symbol test for neutral Start and Stop/Reset legends.
This is typography evidence for the instruction. It is not an OCR model.
"""
import numpy as np
from rectify import read, mono
def compare(v,w,points,out):
    if len(points)!=2 or abs(points[0][2]-points[1][2])>.008:return None
    sizes=out['legends']=[]
    for p in points:
        a,uv=read(v,w,p,.019,.020,.010,.00125)
        if not np.isfinite(uv).all() or np.min(uv)<2 or np.max(uv)>253:return None
        if np.percentile(np.ptp(a.astype(float),axis=2),95)>12:return None
        x=mono(a)
        active=x>33
        def span(r):
            i=np.where(r)[0]
            return int(i[-1]-i[0]+1)if len(i)>0 else 0
        widths=list(map(span,active))
        icon=active[5:12,:]
        ink=active[13:18,:]
        underline=active[19:23,:]
        h=np.max([span(r)for r in icon])
        l,wid=sorted(span(r) for r in ink)[-3::2]
        sizes.append(dict(icon=int(h),text=int(l),longest=int(wid),line=max(widths[19:23])))
        if not (4<=h<=10 and 7<=l<=27 and wid<=29 and max(widths[19:23])>=24):return None
        if int(icon[:,:7].sum())+int(icon[:,-7:].sum())>2:return None
        if np.count_nonzero(icon)<9 or np.count_nonzero(ink)<14:return None
        if np.max(ink.sum(axis=1))>wid:return None
    lengths=np.array([s['text']for s in sizes])
    small=int(np.argmin(lengths))
    if lengths[small]>14 or lengths[1-small]<17 or lengths[1-small]<1.65*lengths[small]:return None
    out['shorter']=small
    return small

def check_turn(v,state,p,p2,n,angle,code,reverse=False):
    """Check a single alternative roll after the wrist legend changes the goal."""
    from footprint import project
    from depth import hand,cloud
    from scipy.spatial.transform import Rotation
    import roll
    pitch=np.arccos(-n[2])
    start=hand(state)
    goal=p2-.155*n
    if np.linalg.norm(start-(p-.155*n))>.014:return False
    if state['opening']*.08>.002:return False
    actual=Rotation.from_quat(state['rot'])*Rotation.from_euler('z',-np.pi/2)
    target=Rotation.from_matrix(roll.pose(n,.6*pitch,angle))
    step=(target*actual.inv()).as_rotvec()
    if np.linalg.norm(step)>1.03:return False
    try:axis=roll.inspect(project(v),p2,n,code,angle,extra_span=np.linalg.norm(p2-p))
    except roll.Unverified as e:
        code['guard']=str(e);return False
    if np.linalg.norm(axis-n)>.015:return False
    points=cloud(v).reshape(-1,3)
    if not np.isfinite(points).all():return False
    # All orderings of the angular sweep and the lateral translation.
    # Cover the arcs between samples by subtracting the point travel bound.
    gaps=code['swept_mm']=[]
    q=points[np.linalg.norm(points-start,axis=1)<.36]
    for part in roll.tool():
        radius=np.linalg.norm(part,axis=1).max()
        loss=radius*np.linalg.norm(step)/48
        sweep=.02
        for f in np.linspace(0,1,25):
            R=(Rotation.from_rotvec(f*step)*actual).as_matrix()
            V=part@R.T
            sweep=min(sweep,roll.separation(q,np.vstack((V+start,V+goal)))-loss)
        end=part@roll.pose(n,pitch,angle).T+p2
        if reverse:
            # Reuse both signed, swept approach volumes verified by
            # roll.inspect. Test the extra straight, tilted exit too.
            M=roll.pose(n,.6*pitch,angle)
            back=.020
            for sign in [-1.,1.]:
                backpose=part*[sign,sign,1.]@M.T+p2
                back=min(back,roll.separation(points,np.vstack([backpose-.155*n,backpose-.185*n])))
        else:
            back=roll.separation(points,np.vstack((end-.095*n,end-.185*n)))
        gaps.extend([1000*sweep,1000*back])
    return min(gaps)>=8.

def resolve(v,w,p,n,angle,r,state=None):
    from footprint import project
    from depth import cloud
    import roll
    if any(max(q['red'],q['blue'])>6. for q in r['centers']):return None
    points=[np.array([p[0],q['y'],q['z']])for q in r['centers']]
    code=r['read_symbols']={}
    j=compare(v,w,points,code)
    if j is None:j=last_row(v,w,points,code)
    if j is None:return None
    if j==0:return p
    p2=points[j]
    delta=float(np.linalg.norm(p-p2))
    if not .032<delta<.064:return None
    # Their common handle may lie more than 11 cm from the second text.
    # Re-measure for this candidate; retain the original support and signed pose.
    try:axis=roll.inspect(project(v),p2,n,code,angle,extra_span=delta)
    except roll.Unverified as e:
        code['guard']=str(e);return None
    if np.linalg.norm(axis-n)>.015:return None
    pts=cloud(v).reshape(-1,3)-p
    # Include the entire lateral transfer before pitching the tool toward
    # the panel and the entire retreat after contact.
    mm=[]
    for a in roll.tool():
        T=roll.pose(n,.6*np.arccos(-n[2]),angle)
        initial=a@T.T-.155*n
        mm.append(1000*roll.separation(pts,np.vstack([initial,initial+p2-p])))
        T=roll.pose(n,np.arccos(-n[2]),angle)
        body=a@T.T+p2-p
        mm.append(1000*roll.separation(pts,np.vstack([body-.095*n,body-.185*n])))
    code['lateral_withdraw_mm']=mm
    if min(mm)<8.:
        if state is None:return None
        options=code['turns']=[]
        for shift in (-np.pi/4,np.pi/4):
            choice=angle+shift
            extra=dict(roll=choice)
            options.append(extra)
            if check_turn(v,state,p,p2,n,choice,extra):
                r['corrected_roll']=choice
                return p2
        return None
    return p2

def last_row(v,w,points,r):
    """Find a plain Start / 0 / Stop row under the three numbered keys.

    The last digit and each small secondary temperature label constrain
    the scale. A word without both neighbors is not an identified control.
    """
    from rectify import bilinear
    if len(points)!=2:return None
    p,q=points
    if not .052<p[1]-q[1]<.068 or abs(p[2]-q[2])>.003:return None
    image,uv=bilinear(v,w,(p+q)/2,.046,.035,.010,.001)
    if not np.isfinite(uv).all() or uv.min()<2 or uv.max()>253:return None
    if np.percentile(np.ptp(image.astype(float),axis=2),99)>10:return None
    plane=mono(image)
    if np.median(plane)>15 or np.percentile(plane[18:25,5:-5],95)>15:return None
    marks=r['plain_rows']=[]
    for threshold in (23,29,35,41,47):
        light=plane>threshold
        def part(top,bottom,x,half,size,height,bias):
            yy,xx=np.where(light[top:bottom,x-half:x+half+1])
            if len(xx)<8:return
            width=int(np.ptp(xx)+1)
            if not size[0]<=width<=size[1] or not height[0]<=np.ptp(yy)+1<=height[1]:return
            if abs((xx.min()+xx.max())*.5-half)>bias:return
            if (np.diff(np.unique(xx))>3).any():return
            return width
        digits=[part(0,11,c,8,(3,9),(5,10),4) for c in (17,46,75)]
        widths=[part(11,19,c,11,(10,18),(3,7),4) for c in (17,46,75)]
        zero=part(24,36,46,8,(4,9),(5,10),4)
        label=part(36,46,46,11,(10,18),(3,7),4)
        words=[part(27,44,c,13,(15,25),(5,10),3) for c in (16,76)]
        if not all(digits+widths+[zero,label]+words):continue
        if np.ptp(widths+[label])>3 or not 3<=words[0]-words[1]<=7:continue
        if not 20<=words[0]<=24 or not 16<=words[1]<=20:continue
        marks.append(dict(threshold=threshold,words=words,digits=digits+[zero],labels=widths+[label]))
    return 0 if len(marks)>=4 else None
