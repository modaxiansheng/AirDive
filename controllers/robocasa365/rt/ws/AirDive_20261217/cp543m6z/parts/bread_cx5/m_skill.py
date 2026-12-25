"""One pick-and-place skill. Inputs: instruction, calibrated RGB-D, measured hand, gripper and base pose.
run(text, frame, send, grab, budget, ground=None, judge=None).
grab(name, camera='left'|'right'|'wrist') must return calibrated RGB-D. A host without it is refused before any motion.
judge(image, nouns) -> one score per noun looks at a wrist close-up just before the final descent.
ground(rgb, phrase) -> list of pixel boxes is optional."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Rot
import m_arm as arm,m_see as see,m_plan as plan,names
from m_words import parse
from pick import Stop,Done
def cells_to_points(P,m,lo,hi,grow=1):
    if grow:m=nd.binary_dilation(m,iterations=grow)
    i=((P[:,0]-see.X0)/see.CELL).astype(int);j=((P[:,1]-see.Y0)/see.CELL).astype(int)
    k=(i>=0)&(i<see.NX)&(j>=0)&(j<see.NY)&(P[:,2]>lo)&(P[:,2]<hi);k[k]=m[i[k],j[k]];return k
# ---------- what and where, from geometry and the relations named in the text ----------
def boxed(S,obj_pts,boxes,name):
    """Fraction of a candidate's pixels inside a grounded box in the view it came from."""
    w=next(x for x in S.views if x['name']==name);c=(see.tow(S.ref,obj_pts)-w['T'][:3,3])@w['T'][:3,:3];uv=c@w['K'].T;uv=uv[:,:2]/uv[:,2:]
    return max((float(((uv>=np.array(b[:2])-3)&(uv<=np.array(b[2:])+3)).all(1).mean())for b in boxes),default=0.)
def choose(S,cands,phrase,ground,note,near=False):
    if len(cands)==1 or not cands:return cands[0] if cands else None
    if ground is None:
        note['ambiguous']=len(cands)
        if near:
            # The robot stands in front of the named basin or drawer, so a clearly nearer thing is meant. The close-up name check still follows.
            o=sorted(cands,key=lambda c:np.linalg.norm(np.median(c['pts'],0)[:2]-[.45,0.]));d=[np.linalg.norm(np.median(c['pts'],0)[:2]-[.45,0.])for c in o]
            return o[0]if d[1]-d[0]>.20 or note.get('last_look')else None
        # After all looks the biggest candidate goes first. The close-up name check may still reject it.
        return max(cands,key=lambda c:c.get('area',c.get('r',0.)))if note.get('last_look')else None
    score=np.zeros(len(cands))
    for w in S.views[-2:]:
        if w['name'].startswith('wrist'):continue
        b=ground(w['rgb'],phrase);note.setdefault('boxes',[]).append([w['name'],phrase,[list(map(float,x))for x in b]])
        area=[max(1.,(x[2]-x[0])*(x[3]-x[1]))for x in b]
        if b and max(area)<.35*w['rgb'].shape[0]*w['rgb'].shape[1]:score+=[boxed(S,c['pts'],b,w['name'])for c in cands]
    o=np.argsort(-score);note['match']=score.tolist()
    return cands[o[0]]if score[o[0]]>.35 and score[o[0]]>score[o[1]]+.25 else None
def pans(H,U2,b):
    """Deep or raised round dishes. Measured plates rise at most 22 mm from floor to rim, pans 28 mm or more. A thin pan floor can lie level with the
    surface it stands on: then only its rim shows, as a raised ring. A pan on a grate shows as a raised round table."""
    out=[d for d in see.flat_dishes(H,U2,b,-.004,.16,.060,(.012,.10),.20)if d['floor']>b+.0135 or d['rim']-d['floor']>.024]
    if out:return out
    for d in see.rings(H,b):
        if d['rim']-d['floor']>.018 and all(np.linalg.norm(d['center']-x['center'])>.08 for x in out):out.append(d)
    for d in see.discs(H,b):
        if not d['foods']and d['floor']>b+.018 and d['cover']>.8 and all(np.linalg.norm(d['center']-x['center'])>.08 for x in out):out.append(dict(center=d['center'],r=d['r']*.8,floor=d['floor'],rim=max(d['rim'],d['floor']),ring=0.,table=True))
    return out
def source(S,leg,ground,note):
    P,C,U=S.points();b=see.counter(P,U);note['counter']=b
    if b is None:return None
    H,U2,C2=S.bev(b+.40);kind=leg['source'];c=[]
    if kind=='plate':
        pp=pans(H,U2,b)
        full=[d for d in see.discs(H,b)if d['foods']];free=[d for d in full if all(np.linalg.norm(d['center']-x['center'])>.07 for x in pp)]
        for d in free or(full if len(pp)>1 else[]):      # a deep plate can look like a second pan
            m=max(d['foods'],key=lambda x:x.sum());lo=max(d['floor']+.004,d['rim']-.004)if d['low']is None else d['low']+.005
            k=cells_to_points(P,m,lo,b+.25,2 if d['low']is None else 1);c.append(dict(pts=P[k],keep=~k,support=d['floor']if d['low']is None else d['low'],area=int(m.sum())))
    elif kind in('sink','drawer'):
        note['recess']=[];note['centres']=[]
        e0=see.front(H,b);HB,UB,CB=S.bev(b-.012);home=None     # below the counter only, so a tap above the basin hides nothing
        rs=see.recess(HB,UB,b,kind,e0)
        if kind=='drawer':
            # The robot stands at the open drawer. The front of a tall neighbour gives false floors further to one side.
            # A drawer floor is wide both ways. The handle of an oven door or a ledge is a strip: no circle of 7 cm fits on it.
            rs=[r for r in rs if r['floor']<=b-.12 and r['area']>=.02];rs=[r for r in rs if r.get('inner',1.)>=.035]or rs
            rs=sorted(rs,key=lambda r:abs(see.xy(*np.nonzero(r['region'])).mean(0)[1]))[:1];home=rs and rs[0];note['front']=round(float(e0),3)
        for r in rs:
            cap=r['floor']+max(.05,.55*(b-r['floor'])) if kind=='drawer' else b-.012
            note['recess'].append([round(r['floor']-b,3),round(r['area'],3)]);note['centres'].append(see.xy(*np.nonzero(r['region'])).mean(0).round(3).tolist());edge=nd.binary_erosion(r['region'],iterations=1)
            near=np.where(nd.binary_dilation(r['region'],iterations=1)&(HB<cap),HB,np.nan);found=see.blobs(near,r['floor'],.008,.26,8)
            if kind=='drawer':found=see.blobs(np.where(edge,near,np.nan),r['floor'],.008,.26,8,1)+found
            for m in found:
                i,j=np.nonzero(m);inside=edge[m].mean();size=max(np.ptp(i),np.ptp(j))*see.CELL
                rise=np.nanmax(HB[m])-r['floor']
                if inside<.6 or size>.36 or rise<.010:continue
                hi=see.top_of(P,cells_to_points(P,m,r['floor']+.005,b+.20,0),r['floor']+.005)+.003 if kind=='sink' else min(cap,np.nanmax(HB[m])+.004)
                k=cells_to_points(P,m,r['floor']+.005,hi,1);x=dict(pts=P[k],keep=~k,support=r['floor'],area=int(m.sum()),cells=m)
                if len(x['pts'])>=20 and all(np.linalg.norm(np.median(x['pts'],0)-np.median(y['pts'],0))>.03 for y in c):c.append(x)
        if kind=='drawer' and not c and home:
            # A flat spoon rises only a few millimetres. It still differs in colour from the level floor around it.
            r=home;f=nd.binary_erosion(r['region'],iterations=4)&np.isfinite(HB)&(abs(HB-r['floor'])<.012)&(UB>.9)
            if f.sum()>150:
                e=np.linalg.norm(CB/255.-np.median(CB[f],0)/255.,axis=-1);e=e>max(.13,4*np.median(e[f]))
                for m in see.blobs(np.where(f&e,HB+1.,np.nan),r['floor'],.9,1.1,14,1):
                    i,j=np.nonzero(m);q=see.xy(i,j);q0=q.mean(0);q=q-q0;w=np.subtract(*np.quantile(q@np.linalg.svd(q,full_matrices=False)[2].T,[.97,.03],axis=0))
                    if not(.05<w[0]<.36 and w[1]<.10):continue
                    k=cells_to_points(P,m,r['floor']-.004,r['floor']+.02,0);c.append(dict(pts=np.c_[P[k][:,:2],np.maximum(P[k][:,2],r['floor']+.004)],keep=~k&~((P[:,2]<r['floor']+.007)&(np.linalg.norm(P[:,:2]-q0,axis=1)<.20)),own=k,support=r['floor'],area=int(m.sum()),flat=True))
                note['flat']=[x['area']for x in c]
                if len(c)>1:c=[max(c,key=lambda x:x['area'])]
        if kind=='drawer'and home and c and not c[0].get('flat'):
            # Only the thick part of a ladle or a brush rises clearly over the floor. Its flat handle belongs to it: it differs in colour from
            # the level floor and touches the raised part. Left in the scene it would forbid every grasp across the thing.
            r=home;f=nd.binary_erosion(r['region'],iterations=2)&np.isfinite(HB)&(abs(HB-r['floor'])<.012)&(UB>.9)
            if f.sum()>150:
                e=np.linalg.norm(CB/255.-np.median(CB[f],0)/255.,axis=-1);e=nd.binary_erosion(r['region'],iterations=1)&np.isfinite(HB)&(HB>r['floor']-.006)&(HB<r['floor']+.035)&(e>max(.13,4*np.median(e[f])));note['grown']=[]
                for x in c:
                    own=np.median(CB[x['cells']],0)/255.;like=e&(np.linalg.norm(CB/255.-own,axis=-1)<.5*np.linalg.norm(own-np.median(CB[f],0)/255.))      # nearer to the thing's colour than to the floor's
                    lab,n=nd.label(nd.binary_dilation(x['cells']|like,np.ones((3,3)),1));ids=np.unique(lab[x['cells']]);g=np.isin(lab,ids[ids>0])&like&~x['cells']
                    i,j=np.nonzero(g|x['cells'])
                    if g.sum()<6 or g.sum()>3*x['cells'].sum()or max(np.ptp(i),np.ptp(j))*see.CELL>.40:continue
                    k=cells_to_points(P,g,r['floor']-.006,r['floor']+.035,0)&x['keep']
                    x.update(pts=np.vstack((x['pts'],np.c_[P[k][:,:2],np.maximum(P[k][:,2],r['floor']+.004)])),keep=x['keep']&~k,area=x['area']+int(g.sum()),cells=x['cells']|g);note['grown'].append(int(g.sum()))
        if kind=='drawer':
            # One object seen past the hand or the front panel can arrive in pieces.
            out=[]
            for x in sorted(c,key=lambda x:-x['area']):
                y=next((y for y in out if np.sqrt(((x['pts'][:,None,:2]-y['pts'][None,:,:2])**2).sum(-1)).min()<.025 and np.ptp(np.vstack((x['pts'],y['pts']))[:,:2],axis=0).max()<.32),None)
                if y is None:out.append(x)
                else:y.update(pts=np.vstack((x['pts'],y['pts'])),keep=x['keep']&y['keep'],area=x['area']+y['area'])
            c=out
            for x in c:
                # The far end of a long object lies under the counter. It has to come forward before it can go up.
                over=float(np.quantile(x['pts'][:,0],.99))-e0+.02
                if over>0:x['pull']=min(over,.16)
                if over>.008:      # it is cut off by the counter edge: the rest is out of sight. A kitchen tool is up to 22 cm long; all of it has to clear the edge
                    x['pull_seen']=x['pull'];x['pull']=float(min(.18,over+max(0.,.22-np.ptp(x['pts'][:,0]))))
                # A tool held away from its middle turns in the pads until it hangs. It then needs that much room over the counter edge,
                # and it is held best where its weight is.
                x['swing']=True;x['long']=bool(np.ptp(x['pts'][:,:2],axis=0).max()>.07)
            note['pull']=[round(x.get('pull',0.),3)for x in c]
    elif kind=='toaster':
        # A slice is a thin slab standing out of the flat top of an appliance.
        idx=nd.distance_transform_edt(~np.isfinite(H),return_distances=False,return_indices=True);F=H[idx[0],idx[1]]
        # Two background estimates: an opening for plain tops, a local median for tops cut by empty slots.
        for bg in(nd.grey_opening(F,size=(13,13)),nd.median_filter(F,size=(25,25))):
            raised=np.isfinite(H)&(see.xy(*np.indices(H.shape))[...,0]<.80)&(H-bg>.020)&(H>b+.11)&(H<b+.36);lab,n=nd.label(nd.binary_closing(raised)&raised);new=[]
            for t,sl in enumerate(nd.find_objects(lab),1):
                g=np.zeros(H.shape,bool);g[sl]=lab[sl]==t
                if g.sum()<10:continue
                q=see.xy(*np.nonzero(g));q=q-q.mean(0);w=np.subtract(*np.quantile(q@np.linalg.svd(q,full_matrices=False)[2].T,[.97,.03],axis=0))
                if not(.006<=w[1]<=.050 and .035<=w[0]<=.18):continue
                ring=nd.binary_dilation(g,iterations=6)&~nd.binary_dilation(g,iterations=1)&np.isfinite(H);top=float(np.median(H[g]));z=float(np.median(H[ring])) if ring.any()else 0.
                if not(z>b+.09 and top-z>.010 and (abs(H[ring]-z)<.035).mean()>.45):continue
                m=see.xy(*np.nonzero(g)).mean(0)
                if any(np.linalg.norm(m-x['mate'])<.03 for x in c):continue
                k=cells_to_points(P,g,z+.004,b+.42,1);new.append(dict(pts=P[k],keep=~k,support=z-.006,area=int(g.sum()),slab=w.tolist(),lift=.08,hidden=.06,mate=m))
            c+=new
        # A cage wire over the same slot splits one slice. Collinear neighbours at one height are merged.
        done=[]
        for x in sorted(c,key=lambda x:-x['area']):
            y=next((y for y in done if np.linalg.norm(x['mate']-y['mate'])<.10 and abs(x['pts'][:,2].max()-y['pts'][:,2].max())<.012 and np.ptp(np.vstack((x['pts'],y['pts']))[:,:2],axis=0).min()<.05),None)
            if y is None:done.append(x)
            else:y.update(pts=np.vstack((x['pts'],y['pts'])),keep=x['keep']&y['keep'],area=x['area']+y['area'])
        c=done
        for x in c:
            # A slice is about 11 cm tall. What is not seen stands in the slot and has to come out before the hand may cross.
            seen=float(np.quantile(x['pts'][:,2],.98))-x['support'];x['hidden']=float(np.clip(.112-seen,.03,.10));x['lift']=x['hidden']+.045      # every measured haul with 22 mm to spare was still caught in the slot
        if len(c)>1:
            h=sorted(c,key=lambda x:x['hidden'])
            if h[1]['hidden']-h[0]['hidden']>.012:c=h[:1]      # the slice stands higher than wires and rims
    elif kind=='counter':
        for m in see.blobs(H,b,.010,.34,12):
            i,j=np.nonzero(m);x=see.xy(i,j)
            if max(np.ptp(i),np.ptp(j))*see.CELL>.34 or x[:,0].max()>1.0:continue
            k=cells_to_points(P,m,b+.005,b+.34,1);c.append(dict(pts=P[k],keep=~k,support=b,area=int(m.sum())))
        if'nested'in leg:c+=leg['nested'](S,P,C,H,b)
    c=[x for x in c if len(x['pts'])>=20]
    for x in c:
        # Holes and gaps inside the object's own outline still belong to it. Left in the scene, they block every lift.
        x.setdefault('own',~x['keep']);g=np.zeros(H.shape,bool);i=((x['pts'][:,0]-see.X0)/see.CELL).astype(int);j=((x['pts'][:,1]-see.Y0)/see.CELL).astype(int);w=(i>=0)&(i<see.NX)&(j>=0)&(j<see.NY);g[i[w],j[w]]=True
        g=nd.binary_fill_holes(nd.binary_closing(np.pad(g,9),np.ones((3,3)),4)[9:-9,9:-9]);x['keep']=x['keep']&~cells_to_points(P,g,x['support']+.004,float(x['pts'][:,2].max())+.012,1)
    note['sources']=[[*np.median(x['pts'],0).round(3).tolist(),x['area']]for x in c]
    c=[x for x in c if all(np.linalg.norm(np.median(x['pts'],0)[:2]-see.tob(S.ref,y)[:2])>.035 for y in note.get('rejected',()))]
    if'pick'in leg:return leg['pick'](S,c,note)
    return choose(S,c,leg['item'],ground,note,kind in('sink','drawer'))
def destination(S,leg,ground,note,src=None):
    P,C,U=S.points();b=see.counter(P,U)
    if b is None:return None
    H,U2,C2=S.bev(b+.40);kind=leg['destination'];c=[]
    if kind=='pan':
        for d in pans(H,U2,b):
            if src is None or np.linalg.norm(d['center']-np.median(src['pts'],0)[:2])>.07:c.append(dict(center=d['center'],r=d['r'],floor=d['floor'],rim=d['rim']))
        if not c and src is not None:
            # No deep floor and no raised rim was measured. If exactly one round dish stands there besides the plate the thing lies on, that is the pan: a shallow one.
            o=[d for d in see.discs(H,b)if not d['foods']and d['cover']>.8 and d['r']>.07 and np.linalg.norm(d['center']-np.median(src['pts'],0)[:2])>d['r']+.05]
            if len(o)==1:c.append(dict(center=o[0]['center'],r=o[0]['r']*.8,floor=o[0]['floor'],rim=max(o[0]['rim'],o[0]['floor'])));note['only_dish']=True
    elif kind in('plate','bowl'):
        di=[d for d in see.discs(H,b)if not d['foods']]
        for d in di:
            if d['cover']>.55:c.append(dict(center=d['center'],r=d['r']*.62,floor=d['floor'],rim=d['rim']))
        for d in see.flat_dishes(H,U2,b,-.004,.03,.045,(.004,.07),.15):
            if all(np.linalg.norm(d['center']-x['center'])>.06 for x in c):c.append(dict(center=d['center'],r=d['r'],floor=d['floor'],rim=d['rim']))
        if src is not None:c=[x for x in c if np.linalg.norm(x['center']-np.median(src['pts'],0)[:2])>.05]
    elif kind=='counter':
        f=np.isfinite(H)&(U2>.96)&(abs(H-b)<.006);f=nd.binary_closing(f,iterations=1);D=nd.distance_transform_edt(f)*see.CELL
        ii,jj=np.nonzero(D>.075);x=see.xy(ii,jj)
        if len(x):
            ref=np.median(src['pts'],0)[:2] if src else np.array([.45,0.]);cost=np.linalg.norm(x-ref,axis=1)+.8*abs(x[:,0]-.52)-1.5*np.minimum(D[ii,jj],.12)
            k=int(cost.argmin());c=[dict(center=x[k],r=float(D[ii[k],jj[k]]),floor=b,rim=b)]
    if kind in('plate','bowl')and len(c)>1:
        big=max(x['r']for x in c);c=[x for x in c if x['r']>.72*big]      # a drain or a lid beside the plate is no second plate
    for x in c:
        a=np.linspace(0,2*np.pi,24,endpoint=False);x['pts']=np.c_[x['center'][0]+.7*x['r']*np.cos(a),x['center'][1]+.7*x['r']*np.sin(a),np.full(24,x['floor'])]
    note['destinations']=[[*np.round(x['center'],3).tolist(),round(x['r'],3),round(x['floor']-b,3),round(x['rim']-b,3)]for x in c]
    return choose(S,c,leg['destination'],ground,note)
def rise_map(S0,S,b):
    """Height maps of the first and the present views on one grid, and where something now stands that did not stand there before."""
    keep=S0.ref;S0.rebase(S.ref)
    try:H0=S0.bev(b+.40)[0]
    finally:S0.rebase(keep)
    H1,U1,_=S.bev(b+.40);return H0,H1,np.isfinite(H0)&np.isfinite(H1)&(H1-H0>.010)&(H1<b+.24)
def landed(S0,S,d,b,note):
    """After a drop: does something new lie inside the destination dish? d: the destination with its centre in world coordinates."""
    H0,H1,new=rise_map(S0,S,b);c=see.tob(S.ref,d['world'])[:2];i,j=np.indices(H1.shape);D=np.linalg.norm(see.xy(i,j)-c,axis=-1);n=int((new&(D<max(.03,.85*d['r']))&(H1>d['floor']+.010)&(H1<d['floor']+.16)).sum())
    note['landed_cells']=n;return n>=10
def resting(S0,S,d,b,note):
    """The thing that now lies in or at the destination dish, as something to pick up again, with its distance from the middle of the dish."""
    H0,H1,new=rise_map(S0,S,b);c=see.tob(S.ref,d['world'])[:2];i,j=np.indices(H1.shape);D=np.linalg.norm(see.xy(i,j)-c,axis=-1)
    lab,n=nd.label(new&(D<d['r']/.62+.05)&(H1>d['floor']+.008)&(H1<d['floor']+.16))
    if not n:note['resting']=None;return None,9.
    g=lab==1+int(np.argmax(nd.sum(lab>0,lab,range(1,n+1))));P=S.points()[0];k=cells_to_points(P,g,d['floor']+.006,d['floor']+.20,1)
    if g.sum()<8 or k.sum()<15:note['resting']=None;return None,9.
    x=dict(pts=P[k],keep=~k,support=d['floor'],area=int(g.sum()));off=float(np.linalg.norm(see.xy(*np.nonzero(g)).mean(0)-c));note['resting']=[round(off,3),x['area']];return x,off
def paint(S,x):return np.median(S.points()[1][x.get('own',~x['keep'])],0)/255.
def stray(S0,S,b,area,color,note):
    """A dropped object on the open counter: a new thing of about the lost object's size on a place that was level and empty."""
    H0,H1,new=rise_map(S0,S,b);c=[];new&=(abs(H0-b)<.012)
    for m in see.blobs(np.where(new,H1,np.nan),b,.010,.24,8,1):
        i,j=np.nonzero(m);x=see.xy(i,j)
        if max(np.ptp(i),np.ptp(j))*see.CELL>.34 or not .22<x[:,0].mean()<.95 or not .25*area<m.sum()<5*area:continue
        P=S.points()[0];k=cells_to_points(P,m,b+.008,b+.24,0);x=dict(pts=P[k],keep=~k,support=b,area=int(m.sum()))
        if k.sum()>=15 and np.linalg.norm(paint(S,x)-color)<.16:c.append(x)
    note['stray']=[[*np.median(x['pts'],0).round(3).tolist(),x['area']]for x in c];return max(c,key=lambda x:x['area'])if c else None
# ---------- joint choice of grasp, route, placement and base offset ----------
def offsets(near=9.,low=False):
    """Small sideways and backward base shifts. The base never drives forward into the counter."""
    o=[(0.,0.)]+[(x,y)for x in(0.,-.08,-.16)for y in np.arange(-.60,.61,.12)if abs(y)>.01 or x<0]
    if near<.32 or low:o+=[(x,y)for x in(-.24,-.32)for y in(-.24,-.12,0.,.12,.24)]      # an object right at the robot's feet needs more room
    return sorted(o,key=lambda a:np.hypot(*a))
def grip_rules(src):
    """A slice in a toaster: finger tips stay clear of the housing, the palm clear of the slice, and an upright hand is preferred over a level one."""
    if 'slab'in src:return dict(low_gap=.012,flat_hand=.35,palm=.012)
    if src.get('flat'):return dict(low_gap=-.001)
    # A tool from a drawer: light, long, thin. Where the weight is matters less than how much of the pads bears on it.
    if src.get('swing'):return dict(lever=1.0 if src.get('long')else None,weak=.2,low_part=.012,raised=1.2)
    return dict(lever=1.0)if src.get('long')else{}
def options(src,P,dst,q,p0,R0,z0,note,**kw):
    out=search(src,P,dst,q,p0,R0,z0,note,**kw)
    if out is None and src.get('pull',0.)>src.get('pull_seen',9.):note['short_pull']=1;src['pull']=src['pull_seen'];out=search(src,P,dst,q,p0,R0,z0,note,**kw)
    if out is None and 'slab'in src:
        for l in(src['hidden']+.022,.08):      # a shelf close above
            if src['lift']>l+.004:
                src['lift']=l;note['short_lift']=round(l,3);out=search(src,P,dst,q,p0,R0,z0,note,**kw)
                if out is not None:break
    return out
def search(src,P,dst,q,p0,R0,z0,note,**kw):
    """Normal clearances first, then one pass with smaller ones. None: no route. note['exhausted'] tells a used-up
    search from a complete one. Effort is a fixed number of steps, so a paused process loses nothing."""
    out=None;note['exhausted']=False
    for tight in(False,True):
        plan.Router.tight=tight
        try:
            # Firm grasps first, over all base positions. A loose or skewed grasp slips, so it is only a fallback.
            if not tight:
                plan.Router.margin=.15
                try:
                    for near in(.35,.8,1.2):
                        try:out=_options(src,P,dst,q,p0,R0,z0,note,firm=near,**dict(kw,work=kw.get('work',40000)//5))
                        except plan.Exhausted:pass
                        if out is not None:break
                finally:plan.Router.margin=.03
                note['firm']=out is not None and near
            if out is None:out=_options(src,P,dst,q,p0,R0,z0,note,**kw)
        except plan.Exhausted:note['exhausted']=True
        finally:plan.Router.limit=None;plan.Router.tight=False
        if out is not None or not note['grasps']:break
    note['tight']=tight;return out
def _options(src,P,dst,q,p0,R0,z0,note,limit=16,work=40000,trace=None,firm=None,stay=False,centre=False,flip=False):
    plan.Router.limit=arm.WORK[0]+work;scene=P[src['keep']]
    # The level floor under the object is no obstacle for the finger tips: every grasp keeps its own distance to it. Counted as one, it forbids all low grasps.
    if 'slab'not in src:scene=scene[~((abs(scene[:,2]-src['support'])<.006)&(np.linalg.norm(scene[:,:2]-np.median(src['pts'],0)[:2],axis=1)<.25))]
    G=plan.grasps(src['pts'],src['support'],plan.thin(scene,.006),tilts=(0.,.35,-.35,.7,-.7,1.,-1.,1.25,-1.25),avoid=note.get('lost',()),**grip_rules(src));G=[g for g in G if sum(g['hit'])<=2]
    note['grasps']=len(G);note['why']=[]
    best={}
    for g in G:
        c=best.setdefault((round(g['yaw'],2),round(g['tilt'],2)),[])      # up to two different places per orientation
        if len(c)<2 and all(np.linalg.norm(g['p']-x['p'])>.015 for x in c):c.append(g)
    G=sorted((g for c in best.values()for g in c),key=lambda g:-g['score'])
    if not G:return None
    if firm:G=[g for g in G if g['score']>G[0]['score']-firm]
    from collections import Counter
    O=offsets(np.median(src['pts'],0)[0],bool(src.get('swing')))      # a thing in a drawer lies low and close: the folded arm needs room
    if centre and dst is not None:
        # The arm could not make the crossing from where the robot stood. Stand between the two places.
        mid=(np.median(src['pts'],0)[1]+dst['center'][1])/2;O=sorted(O,key=lambda o:(abs(o[1]-mid)>.07,abs(o[1]-mid),abs(o[0])))
    for off in [(0.,0.)]if stay else O:
        d=np.array([off[0],off[1],0.]);a=np.median(src['pts'],0)[:2]-off
        if not(.28<a[0]<.90 and np.hypot(*a)<.92):continue
        if dst is not None:
            e=dst['center']-off
            if not(.22<e[0]<.90 and np.hypot(*e)<.92):continue
        r=plan.Router(scene-d,z0,q);tally=Counter();n=0;up=np.array([-src.get('pull',0.),0,src.get('lift',.07)])
        turn=np.diag([-1.,-1.,1.]);C=[(g,R)for g in G for first in(plan.nearest(g['R'],R0)@(turn if flip else np.eye(3)),)for R in(first,first@turn)]
        E=r.ends(q,[(g['p']-d,R,plan.OPEN)for g,R in C]);ok=[k for k,b in enumerate(E)if not b]
        for k,b in zip(ok,r.ends(q,[(C[k][0]['p']-d+up,C[k][1],max(.02,C[k][0]['width']))for k in ok])):E[k]=b and'lifted'
        for i,g in enumerate(G):
            for R,bad in((C[2*i][1],E[2*i]),(C[2*i+1][1],E[2*i+1])):
                if bad:tally[bad]+=1;continue
                n+=1;way,why=r.go(q,p0,R0,g['p']-d,R,plan.OPEN,vertical=False,checked=True)
                if way is None:tally['pick route']+=1;note['last_pick']=why[:5];continue
                if dst is None:return dict(g=g,R=R,way=way,off=off,place=None)
                put,why=puts(r,way['q'],g,R,src,dst,d)
                if put is None:tally['place']+=1;note['last_place']=why;break
                return dict(g=g,R=R,way=way,off=off,place=put)
            if n>=limit:break
        note['why'].append([off,dict(tally)])
        if trace:print(arm.WORK[0],off,dict(tally),note.get('last_pick'),note.get('last_place'),flush=True)
    return None
def puts(r,q,g,R,src,dst,d):
    """Release poses over the destination. Unseen lower parts are taken down to the measured support."""
    base=src['support']-src.get('hidden',0.);low=src['pts'].copy();low[:,2]=base
    X=np.vstack((src['pts'],low));L=(X-g['p'])@R;lo,hi=L.min(0)-.003,L.max(0)+.003;lo[2]=max(lo[2],-.028)
    seen=(src['pts']-g['p'])@R;load=(np.maximum(lo,seen.min(0)-.02),hi);why=[]
    yaw=np.arctan2(R[1,0],R[0,0]);up=plan.frame(yaw,0.)
    if np.trace(up.T@R)<np.trace((up@np.diag([-1.,-1,1])).T@R):up=up@np.diag([-1.,-1.,1.])
    for base_R in((R,)if abs(g['tilt'])<.1 else(plan.frame(yaw,.35*np.sign(g['tilt'])),up,R)):
        base_R=plan.nearest(base_R,R)
        plans=[]
        for dyaw in(0,.6,-.6,1.2,-1.2):
            R1=Rot.from_rotvec([0,0,dyaw]).as_matrix()@base_R;Y=L@R1.T;away=(Y.min(0)+Y.max(0))/2;under=-Y[:,2].min()
            plans+=[(np.r_[dst['center']-d[:2]-away[:2],dst['floor']+under+h],R1,h)for h in(.012,.030,.055)]
        verdict=r.ends(q,[(p1,R1,max(.02,g['width']))for p1,R1,h in plans])
        for y in range(5):
            for (p1,R1,h),bad in zip(plans[3*y:3*y+3],verdict[3*y:3*y+3]):
                if bad:why.append(bad);continue
                tops=[0.]
                if src.get('swing')and dst['floor']>g['p'][2]:tops.insert(0,float(dst['floor']+max(.12,np.linalg.norm(src['pts']-g['p'],axis=1).max()+src.get('pull',0.))+.04))
                for top in tops:
                    way,w=r.go(q,g['p']-d,R,p1,R1,max(.02,g['width']),load,lift=src.get('lift',.07),checked=True,pull=src.get('pull',0.),top=top)
                    if way is not None:break
                if way is None:why=w[:6];break
                for u in(p1+[0,0,.30],p1+[0,0,.24],p1+[-.16,0,.22],p1+[-.22,0,.16]):
                    if r.leg(way['q'],p1,R1,u,R1,plan.OPEN,tolerate=6)[0]is not None:return dict(way=way,p=p1,R=R1,exit=u,drop=h),None
                why=['exit']
    return None,why
# ---------- feedback execution ----------
class Hand:
    def __init__(self,v,send,budget,log):
        self.v=v;self.s={k:v[k]for k in('hand','opening','base','quat','arm','rot')};self.send=send;self.budget=budget;self.n=0;self.log=log
        self.q=arm.solve(arm.START,*self.pose(rel=True),pull=.02)[0]
        self.close=0.;self.trail=[];self.mark()
    def mark(self,step=.05):
        """Remember where the hand has been, in world coordinates. The way it came is free, so it is also the way back."""
        p,R=self.pose();w=see.tow(self.s,p)
        if self.trail and np.linalg.norm(w-self.trail[-1][0])<=step:return
        for j in range(len(self.trail)-2):
            # Back near an earlier place: the round trip in between is not part of the way home.
            if np.linalg.norm(w-self.trail[j][0])<.04:del self.trail[j+1:];break
        self.trail.append((w,R))
    def home(self,stage='return'):
        """Back along the hand's own trail to where it started. Never a new straight line through unknown space under wall cabinets."""
        return self.back(0,stage)
    def back(self,k,stage='return',hold=None,cap=.032):
        """Retrace the trail down to its entry k."""
        k=max(0,min(k,len(self.trail)-1));T=self.trail[k:];ok=True;X=np.array([w for w,R in T]+[see.tow(self.s,self.pose()[0])]);use=[0,len(X)-1];todo=[(0,len(X)-1)]
        while todo:
            # Corners only: every skipped point lies within 2.5 cm of the straight piece that replaces it.
            i,j=todo.pop()
            if j-i<2:continue
            u=X[j]-X[i];L=max(np.linalg.norm(u),1e-9);t=np.clip((X[i+1:j]-X[i])@u/L**2,0,1);d=np.linalg.norm(X[i+1:j]-X[i]-t[:,None]*u,axis=1);m=int(d.argmax())
            if d[m]>.025:use.append(i+1+m);todo+=[(i,i+1+m),(i+1+m,j)]
        for i in sorted(use)[::-1][1:]:
            w,R=T[i];a=see.tob(self.s,w)
            if i>0 and np.linalg.norm(a-self.pose()[0])<.05:continue
            ok=self.follow(a,R,stage,tol=.03,rot=.2,slack=-30,trace=False,hold=hold,cap=cap)
        self.trail=self.trail[:k+1];return ok
    def pose(self,rel=False):
        p=see.tob(self.s,self.s['hand']);return (p-[0,0,self.s['base'][2]]if rel else p),see.handrot(self.s)
    def gap(self):return float(self.s['opening'])*.08
    def tick(self,dp,dr,stage,base=None):
        if self.n>=self.budget:raise Stop('budget')
        cmd={'action.end_effector_position':np.clip(np.asarray(dp)/.05,-1,1),'action.end_effector_rotation':np.clip(np.asarray(dr)/.5,-1,1),
             'action.gripper_close':np.array([float(self.close)]),'action.control_mode':np.array([0. if base is None else 1.]),'action.base_motion':np.zeros(4)if base is None else np.asarray(base,float)}
        done,s=self.send(cmd,stage);self.n+=1;self.s={k:s[k]for k in self.s}
        self.q=arm.solve(self.q,*self.pose(rel=True),n=5)[0]
        if done:raise Done('native end')
    def follow(self,p1,R1,stage,tol=.006,rot=.06,cap=.032,hold=None,slack=30,spin=.10,pry=None,trace=True):
        """Track a straight line with a moving reference and velocity damping (a level hand answers slowly and used to swing
        3-4 cm past the line). Reports stall, never assumes arrival."""
        p,R=self.pose();a,A=p.copy(),R.copy();L=np.linalg.norm(p1-a);th=Rot.from_matrix(R1@A.T).as_rotvec();ang=np.linalg.norm(th)
        n=max(1,int(np.ceil(max(L/cap,ang/spin))));k=0;acc=np.zeros(3);best=9.;still=0;t=0;past=[];last=p.copy()
        while True:
            p,R=self.pose();e=np.linalg.norm(p1-p);w=np.linalg.norm(Rot.from_matrix(R1@R.T).as_rotvec());v=p-last;last=p
            if k>=n and e<tol and w<rot and(tol>.007 or np.linalg.norm(v)<.0035):break
            f=min(1.,k/n);ref=a+(p1-a)*f
            if np.linalg.norm(ref-p)<.06 or k==0:k=min(n,k+1)
            f=k/n;ref=a+(p1-a)*f;RR=Rot.from_rotvec(th*f).as_matrix()@A
            d=ref-p;acc=np.clip(acc*.9+.15*d,-.02,.02)if k>=n and np.linalg.norm(v)<.002 else acc*.8;damp=7.0*(((p1-a)/max(L,1e-6)if k<n else(p1-p)/max(e,1e-6))*min(.0115,L/n,0.08*e)-v)
            dr=Rot.from_matrix(RR@R.T).as_rotvec()
            self.tick(np.clip(1.15*d+acc+damp,-.05,.05),np.clip(1.1*dr,-.4,.4),stage);t+=1
            if trace:self.mark()
            if hold is not None and self.gap()<hold:self.note(stage,t,p1,'slipped');raise Stop('slipped')
            if pry is not None and self.gap()>pry:self.note(stage,t,p1,'pried');raise Stop('pried')
            score=e+.1*w
            if score<best-.0012 or k<n:best=min(best,score);still=0 if score<=best+1e-9 or k<n else still+1
            else:still+=1
            past.append(p);rest=len(past)>8 and np.linalg.norm(p-past[-9])<.008      # a hand that still swings back to the line has not stalled
            if(still>=14 and rest)or still>=45 or t>n+slack+60:self.note(stage,t,p1,'stall');return False
        self.note(stage,t,p1,'ok');return True
    def note(self,stage,t,goal,res):
        p,R=self.pose();self.log.append(dict(stage=stage,steps=t,error_mm=round(1000*float(np.linalg.norm(goal-p)),1),gap_mm=round(1000*self.gap(),1),result=res))
    def settle(self,p1,R1,stage,n=18):
        """Let the hand come to rest on the grasp pose. It can swing by a centimetre after a long descent, and the pads then close beside or above the object."""
        last=self.pose()[0];v=np.zeros(3)
        for i in range(n):
            p,R=self.pose();self.tick(np.clip(p1-p-5*v,-.035,.035),np.clip(Rot.from_matrix(R1@R.T).as_rotvec(),-.1,.1),stage);q=self.pose()[0]
            if i>=2 and np.linalg.norm(q-last)<.0015 and np.linalg.norm(q-p1)<.007:break
            v=q-last;last=q
        self.note(stage,i+1,p1,'ok')
    def up(self,z,stage,R=None,tol=.02):
        """Raise the hand. Under an overhang it first goes back towards the robot, then up."""
        p,A=self.pose();R=A if R is None else R
        if z<=p[2]+.01 or self.follow(np.r_[p[:2],z],R,stage,tol=tol,slack=-35):return True
        for x in(.42,.32):
            p=self.pose()[0]
            if p[0]>x+.03:self.follow(np.array([x,p[1]*.9,max(p[2]-.03,.95)]),R,'back under',tol=.03,slack=-40)
            p=self.pose()[0]
            if self.follow(np.r_[p[:2],z],R,stage,tol=.03,slack=-35):return True
        return False
    def clear(self,z):
        """Up out of the work area for a free look: a little up, back towards the robot with the hand upright, then the rest. A straight raise from far out ends under wall cabinets."""
        self.home();p,R=self.pose();U=plan.nearest(plan.frame(np.pi/2,0.),R)
        self.follow(np.array([min(p[0],.38),p[1],max(p[2],min(z,1.30))]),U,'raise',tol=.03,rot=.15,slack=-20)
        self.up(z,'raise',U,tol=.03);return U
    def grip(self,close,n,stage,at=None):
        self.close=float(close);p,R=self.pose()if at is None else at;last=9.;same=0;q=None
        for i in range(n):
            o=q;q,A=self.pose();o=q if o is None else o;self.tick(np.clip(p-q-4*(q-o),-.02,.02),np.clip(Rot.from_matrix(R@A.T).as_rotvec(),-.1,.1),stage)
            g=self.gap();same=same+1 if abs(g-last)<.0004 else 0;last=g
            if same>=4 and i>=7:break
        self.note(stage,i+1,p,'ok')
    def drive(self,off,stage='base'):
        """Closed-loop planar base shift, measured by the base pose."""
        b0=self.s['base'][:2].astype(float).copy();M=see.yawmat(self.s['quat'])[:2,:2];goal=np.asarray(off,float);last=0.;still=0
        for t in range(110):
            x=(self.s['base'][:2]-b0)@M;e=goal-x;d=np.linalg.norm(e)
            if d<.012:break
            v=e/d*np.clip(.235+10.*d,.28,.70)      # the base hardly moves below a command of .25
            self.tick(np.zeros(3),np.zeros(3),stage,np.r_[v,0.,0.])
            y=(self.s['base'][:2]-b0)@M;still=still+1 if np.linalg.norm(y-x)<.0008 else 0
            if still>12:break
        for _ in range(3):self.tick(np.zeros(3),np.zeros(3),stage,np.zeros(4))
        x=(self.s['base'][:2]-b0)@M;self.log.append(dict(stage=stage,steps=t,moved=x.round(3).tolist(),want=goal.tolist()))
        if np.linalg.norm(x)>.03:self.trail=[];self.mark()      # the old trail was a way for the arm from where the robot stood then
        return float(np.linalg.norm(goal-x))<.05
def haul(h,pts,stage,lim,note,cap,tol,end=None,probe=0.,strict=True,reflex=True):
    """Move a held thing along waypoints. A gap that opens means something else pulls at the payload: its lower part still stands in a slot,
    or it is caught under an edge. Then the hand goes back a little. If it was moving sideways it rises before it tries again; if it was
    rising it first comes towards the robot, where it came from. False when the last leg stalled."""
    pts=[(np.array(a,float),A)for a,A in pts];i=0;n=0;ok=True
    while i<len(pts):
        a,A=pts[i];last=i==len(pts)-1;p0=h.pose()[0];ref=h.gap()+.0010 if n<4 and reflex else None;name=end if last and end else stage
        try:
            d=a-p0;L=np.linalg.norm(d)
            if probe and i==0 and L>probe+.01 and abs(d[2])<.7*L:
                # the first sideways centimetres slowly: if the payload is not free yet, little force builds up
                m=p0+d*probe/L;Rm=A if L<1e-6 else plan.Slerp([0,1],Rot.from_matrix([h.pose()[1],A]))(probe/L).as_matrix()
                h.follow(m,Rm,stage,tol=.008,cap=.007,hold=lim,spin=.05,pry=ref)
            if not reflex and last and end and n<4:
                # Only the touch-down is watched: the last 10 cm of the way down, with the gap as it is then.
                if L>.10:h.follow(a-d/L*.10,A,name,tol=.015,cap=cap(i,last),hold=lim,spin=.05)
                ref=h.gap()+.0010
            ok=h.follow(a,A,name,tol=tol(i,last),cap=cap(i,last),hold=lim,spin=.05,pry=ref)
        except Stop as e:
            if str(e)!='pried':raise
            if last and end and np.linalg.norm(h.pose()[0]-a)<.10:
                # The payload met the surface before the hand reached its planned height: it reaches further down than it looked, or it hangs. It stands. Let go here.
                note['touched']=round(float(np.linalg.norm(h.pose()[0]-a)),3);return True
            if not reflex:n=4;continue      # a tool that turns in the pads changes the gap by itself: go on
            n+=1;note['pried']=note.get('pried',0)+1;p,R=h.pose();u=(a-p0)/max(np.linalg.norm(a-p0),1e-6)
            h.follow(p-.02*u,R,'ease',tol=.008,cap=.008,hold=lim,slack=-30);p=h.pose()[0]
            if u[2]>.7:
                q=np.array([max(.27,p[0]-.05),p[1],p[2]]);h.follow(q,R,'towards',tol=.01,cap=.012,hold=lim,slack=-30);sh=h.pose()[0]-p;pts[i]=(a+[sh[0],sh[1],0.],A)
            else:
                z=p[2]+.03;h.follow(np.r_[p[:2],z],R,'free',tol=.01,cap=.012,hold=lim,slack=-30);z=h.pose()[0][2]
                for j in range(i,len(pts)-1):pts[j]=(np.r_[pts[j][0][:2],max(pts[j][0][2],z)],pts[j][1])
            continue
        if not ok and not last and strict:raise Stop('carry stalled')
        i+=1
    return ok
class NoView(Exception):pass
def look(grab,tag,which=('left','right')):
    """Calibrated RGB-D from the named cameras. Never replaced by another view."""
    out=[]
    for c in which:
        try:v=grab(tag+'_'+c,camera=c)
        except TypeError as e:raise NoView('host grab() takes no camera: '+str(e)[:80])
        if v is None or any(v.get(k)is None for k in('rgb','depth','K','T')):raise NoView('host gives no RGB-D from the %s camera'%c)
        out.append((c,v))
    return out
def closeup(grab,src,leg,judge,note,tag):
    """Look at the chosen object from the wrist just before the descent. True, False or None (not decidable)."""
    v=look(grab,tag,('wrist',))[0][1];p=(see.tow(v,src['pts'])-v['T'][:3,3])@v['T'][:3,:3];p=p[p[:,2]>.03]
    if len(p)<5:note['name_check']=dict(verdict=None,why='behind the camera');return None
    uv=p@v['K'].T;uv=uv[:,:2]/uv[:,2:];h,w=v['rgb'].shape[:2];seen=float(((uv>0)&(uv<[w,h])).all(1).mean())
    note['name_check']=n=dict(seen=round(seen,2),box=np.quantile(uv,[.02,.98],axis=0).round(1).ravel().tolist(),verdict=None)
    if seen<.5:n['why']='outside the wrist view';return None
    if judge is None:n['why']='no judge';return None
    try:n.update(names.decide(judge,v['rgb'],uv,leg))
    except (RuntimeError,OSError,ValueError)as e:n['why']='judge failed: '+repr(e)[:120]
    return n['verdict']
PARK=[(.22,.26,1.36),(.22,-.26,1.36)]
def run(text,v,send,grab,budget,ground=None,judge=None):
    leg=parse(text);log=[];r=dict(leg=leg,log=log,tries=[],stage='parse')
    if leg is None:return dict(r,reason='unsupported instruction')
    if leg['destination']in('cabinet','sink','cutting board','tray')or leg['source']in('cabinet','pan','bowl'):return dict(r,reason='unsupported support')
    h=Hand(v,send,budget,log);rejected=[];lost=[];parks=PARK
    try:
        S=see.Scene();S.add(v,h.q,'left')
        for c,f in look(grab,'start',('right',)):S.add(f,h.q,c)
        S0=S;dropped=None;area=0;color=None;anew=None;best_ref=None
        for attempt in range(9):
            note=dict(rejected=[list(x)for x in rejected],lost=list(lost),last_look=r.get('parked',0)>=2);r['tries'].append(note);src=lost_one=None
            if anew is not None:lost_one=src=anew[0];dropped=anew[1];anew=None;note['again']=True
            if dropped is not None and not note.get('again'):
                # The object left its place and was lost on the way. First look where it should go, then on the open counter.
                b=see.counter(*S.points()[::2]);note['after_drop']=True
                if b is not None:
                    # A thing that lies at its goal ends the episode by itself once the hand is away. Without that end the belief was wrong: go on.
                    if leg['destination']!='counter'and r.setdefault('believed',0)<1 and landed(S0,S,dropped,b,note):r['believed']+=1;away(h);S=refresh(h,grab,'believed%d'%attempt)
                    lost_one=stray(S0,S,b,area,color,note)if leg['destination']!='counter'or r.setdefault('believed',0)<1 else None
                    if lost_one is not None and leg['destination']=='counter':r['believed']+=1;away(h);S=refresh(h,grab,'believed%d'%attempt);lost_one=None
                src=lost_one
            if src is None:src=source(S,leg,ground,note)
            if leg['source']=='drawer'and lost_one is None and note.get('front',1.)<.27 and not r.get('stood_back'):
                # The open drawer reaches from the counter front towards the robot. Standing this close, its floor lies beside the robot's
                # feet: out of the cameras' sight and out of the arm's reach from above. Step back first.
                r['stood_back']=1;note['stood_back']=round(min(.20,.33-note['front']),3);note['drove']=[h.drive((-note['stood_back'],0.))]
                for c_,f_ in look(grab,'back%d'%attempt):S.add(f_,h.q,c_)
                src=source(S,leg,ground,note)
            dst=None if note.get('again')else destination(S,leg,ground,note,src)
            if dst is None and dropped is not None and src is not None:dst=dict(dropped,center=see.tob(S.ref,dropped['world'])[:2])
            if src is None or dst is None:
                parked=r.setdefault('parked',0);side=0
                if r.setdefault('sideways',0)<2 and note.get('counter')is not None and((src is None and leg['source']=='plate')or(dst is None and leg['destination']in('plate','bowl','pan'))):side=see.cut_dish(S.bev(note['counter']+.40)[0],note['counter'])
                if side and src is not None and side*np.median(src['pts'][:,1])>.30:side=0      # that is the plate the object lies on, not the missing destination
                if side and side!=r.setdefault('side_way',side):side=0      # never back and forth
                if side:
                    # A dish leaves the picture at one side. Move along the counter to see all of it.
                    r['sideways']+=1;note['cut_dish']=side;note['drove']=[h.drive((0.,.28*side))]
                    for c,f in look(grab,'side%d'%attempt):S.add(f,h.q,c)
                    continue
                if parked>=2:raise Stop('no unique source'if src is None else'no unique destination')
                r['parked']+=1;p,R=h.pose()
                if not parked:
                    if p[1]<-.10:parks=PARK[::-1]      # the near side first
                    Q=S.points()[0];full=[int(((abs(Q-np.array(t))<[.16,.20,.30])).all(1).sum())for t in parks];note['park_blocked']=full
                    if full[0]>40 and full[1]<full[0]/3:parks=parks[::-1]      # a tall neighbour stands there
                target=np.array(parks[parked])
                h.close=0.;R=h.clear(target[2]);h.follow(target,R,'park',tol=.02,slack=-30)
                for c,f in look(grab,'park%d'%parked):S.add(f,h.q,c)
                if src is None and leg['source']in('sink','drawer')and note.get('centres'):
                    # The near wall hides part of a basin from the fixed cameras. Look straight down with the wrist camera.
                    c0=note['centres'][min(parked,len(note['centres'])-1)];p=h.pose()[0];up=plan.nearest(plan.frame(np.pi/2,0.),h.pose()[1])
                    h.follow(np.array([np.clip(c0[0]+.02,.30,.58),np.clip(c0[1],-.45,.45),1.30]),up,'look down',tol=.03)
                    for c,f in look(grab,'down%d'%parked,('wrist','left','right')):S.add(f,h.q,c)
                continue
            p,R=h.pose();P=S.points()[0];z0=h.s['base'][2];h.close=0.
            hard=dict(centre=r.get('hard',0)>0,flip=r.get('hard',0)%2==1)
            best=options(src,P,dst,h.q,p,R,z0,note,**hard)
            if best is None and r.setdefault('replanned',0)<1:
                # A bad arm posture can block every route. Go to the neutral side pose once and plan again from there.
                r['replanned']+=1;h.home('neutral');lost=[(x[0],x[1])for x in lost];S=refresh(h,grab,'neutral%d'%attempt);continue
            if best is None:
                raise Stop('planning work limit reached'if note.get('exhausted')else'no reachable clear route')
            note.update(off=best['off'],grasp=dict(p=best['g']['p'].tolist(),width=best['g']['width'],under=best['g']['under'],yaw=best['g']['yaw'],tilt=best['g']['tilt']),limit=best['way']['limit'],drop=best['place']['drop'])
            for shift in range(3):
                if np.hypot(*best['off'])<=.01:break
                if shift==2:raise Stop('base shift not sufficient')
                # Views taken before the shift stay valid: they are kept in world coordinates, and the plate or the object
                # can leave the picture when the base moves.
                note['drove']=note.get('drove',[])+[h.drive(best['off'])]
                for c,f in look(grab,'moved%d_%d'%(attempt,shift)):S.add(f,h.q,c)
                src2=source(S,leg,ground,note)if lost_one is None else stray(S0,S,see.counter(*S.points()[::2])or 0.,area,color,note);dst2=destination(S,leg,ground,note,src2);best=None
                if src2 is None or dst2 is None:break
                src,dst=src2,dst2;p,R=h.pose();P=S.points()[0];best=options(src,P,dst,h.q,p,R,z0,note,stay=True,flip=hard['flip'])
                if best is None and shift<1:best=options(src,P,dst,h.q,p,R,z0,note,**hard)
                if best is None and r.setdefault('replanned',0)<1:break      # look and plan again, if need be from the neutral pose
                if best is None:raise Stop('planning work limit reached after base shift'if note.get('exhausted')else'no route after base shift')
            if best is None:continue
            r['stage']='pick';ok=True;best_ref=S.ref
            for i,(a,A)in enumerate(best['way']['way']):
                last=i==len(best['way']['way'])-1
                if last:
                    named=closeup(grab,src,leg,judge,note,'close%d'%attempt)
                    if named is False and len(note['sources'])<2:named=None;note['name_check'].update(verdict=None,overruled='only object at the named place')      # a weak check may choose between things, not veto the only one
                    if named is False:break
                ok=h.follow(a,A,'descend'if last else'approach',tol=.005 if last else .012,cap=.022 if last else .035)
                if not ok and not last:break
            if not last:
                # The hand did not get there. Back off, look again and take another grasp.
                if r.setdefault('stalled',0)>=2:raise Stop('approach stalled')
                r['stalled']+=1;note['failed']='approach stalled';lost.append(((best['g']['p']-np.median(src['pts'],0)).tolist(),best['g']['yaw']));p,R=h.pose()
                h.follow(np.r_[max(.30,p[0]-.10),p[1],max(p[2],best['way']['z'])],R,'back',tol=.02);S=refresh(h,grab,'stall%d'%attempt);continue
            if note['name_check']['verdict']is False:
                # Not the named thing. Back off and take the next candidate, or stop without touching anything.
                rejected.append(see.tow(S.ref,np.median(src['pts'],0)).tolist());p,R=h.pose();h.follow(np.r_[p[:2],best['way']['z']],R,'leave',tol=.02);S=refresh(h,grab,'other%d'%attempt)
                if len(rejected)>2:raise Stop('no candidate matches the name')
                continue
            if not ok and log[-1]['error_mm']>10:
                note['failed']='descent blocked';lost.append((best['g']['p']-np.median(src['pts'],0),best['g']['yaw']))
                h.follow(best['way']['way'][-2][0],A,'back out',tol=.02);S=refresh(h,grab,'again%d'%attempt);continue
            rel=(best['g']['p']-np.median(src['pts'],0)).tolist();lost.append((rel,best['g']['yaw']))      # used only if this grasp fails
            area=max(area,src['area']);color=paint(S,src)if color is None else color;dropped=None;h.settle(a,A,'settle');note['pad']=best['g']['pad'];off=np.linalg.norm(a-h.pose()[0])
            h.grip(1,32,'close',(a,A)if off<.010 else None);held=h.gap();note['held_mm']=round(1000*held,1);wide=1000*(held-best['g']['width']);note['wider_mm']=round(wide,1);redo=r.setdefault('put_back',0)<2
            lift=best['place']['way']['way'];nl=best['place']['way']['lead']
            good=held>max(.0032,.35*best['g']['width'])      # an empty gripper closes to 2.1 mm
            if good and wide>14 and redo:
                # Much thicker than it looks here: the pads sit on a widening part and will be squeezed off. Nothing has been lifted yet.
                r['put_back']+=1;note['failed']='put back, much wider than seen';lost[-1]=(rel,best['g']['yaw'],.030);h.grip(0,14,'reopen');p,R=h.pose()
                h.follow(best['way']['way'][-2][0],A,'back out',tol=.02,slack=-30);S=refresh(h,grab,'wide%d'%attempt);continue
            low=(a,A);k0=len(h.trail)-1
            if good:
                try:
                    haul(h,lift[:nl],'lift',max(.0029,.5*held),note,lambda k,last:.015 if k==0 else .022,lambda k,last:.015 if k==nl-1 else .008,strict=False,reflex=not src.get('swing'))
                    good=h.gap()>max(.0029,.5*held)
                except Stop as e:
                    if str(e)!='slipped':raise
                    good=False;lost[-1]=(rel,best['g']['yaw'],.022)
            if good:
                # Depth check: the original location must be empty once the hand is up.
                S2=see.Scene()
                for c,f in look(grab,'lift%d'%attempt):S2.add(f,h.q,c,hold=True)
                Q=S2.points()[0];m0=np.median(src['pts'],0);left=(np.linalg.norm(Q[:,:2]-m0[:2],axis=1)<.02)&(abs(Q[:,2]-src['pts'][:,2].max())<.008)
                note['remaining']=int(left.sum());good=left.sum()<6
            crept=1000*(held-h.gap());note['crept_mm']=round(crept,1)
            if good and crept>max(2.,60*held)*(2 if leg['source']=='toaster'else 1)and redo:      # a slice set back into its slot does not stand as it stood
                # The gap keeps shrinking: the object is sliding out. Set it down where it came from and hold it elsewhere.
                r['put_back']+=1;note['failed']='put back, sliding';lost[-1]=(rel,best['g']['yaw'],.030)
                for b_,B in[*lift[:nl-1][::-1],(low[0]+[0,0,.004],low[1])]:h.follow(b_,B,'set down',tol=.010,cap=.018,slack=-25)
                h.grip(0,14,'reopen');h.follow(best['way']['way'][-2][0],low[1],'back out',tol=.02,slack=-30);S=refresh(h,grab,'slide%d'%attempt);continue
            if not good:
                note['failed']='not held';h.grip(0,12,'reopen');p,R=h.pose()
                h.up(max(p[2],best['way']['z']),'rise',R);S=refresh(h,grab,'retry%d'%attempt);continue
            r['stage']='place';w=best['place']['way']['way'][nl:];lim=max(.0029,.45*held)
            try:
                ok=haul(h,w,'carry',lim,note,lambda i,last:.016,lambda i,last:.006 if last else .015,end='lower',probe=.03,reflex=not src.get('swing'))
                if not ok and log[-1]['error_mm']>45:raise Stop('carry stalled')
            except Stop as e:
                if str(e)=='carry stalled'and r.setdefault('hard',0)<3:
                    # The arm cannot make this crossing. Take the thing back the way it came, put it down, and choose another way.
                    r['hard']+=1;note['failed']='carry stalled';r['stage']='pick'
                    try:
                        h.back(k0,'bring back',hold=lim,cap=.016);h.follow(low[0]+[0,0,.004],low[1],'set down',tol=.010,cap=.016,slack=-25,hold=lim)
                    except Stop as e2:
                        if str(e2)!='slipped':raise
                    h.grip(0,14,'reopen');p,R=h.pose();h.up(max(p[2],best['way']['z']),'rise',R);S=refresh(h,grab,'hard%d'%attempt);continue
                if str(e)!='slipped':raise
                # Dropped on the way. Look again: it has often fallen back to where it came from.
                note['failed']='dropped';r['stage']='pick';dropped=dict(dst,world=see.tow(S.ref,np.r_[dst['center'],dst['floor']]));h.grip(0,12,'reopen');p,R=h.pose();h.up(min(1.40,p[2]+.10),'rise',R);S=refresh(h,grab,'drop%d'%attempt);continue
            h.grip(0,14,'release');r['stage']='retreat';p,R=h.pose()
            h.follow(best['place']['exit']+best_shift(best,p),R,'retreat',tol=.02,cap=.035)
            for _ in range(12):h.tick(np.zeros(3),np.zeros(3),'settle')
            if leg['destination']=='counter'or r.setdefault('placed',0)>=2:return dict(r,reason='placed without native end',steps=h.n)
            # Placed, but the episode goes on: the thing does not lie well. Look where it lies now and put it nearer to the middle.
            r['placed']+=1;h.home();S=refresh(h,grab,'placed%d'%attempt);b=see.counter(*S.points()[::2]);d=dict(dst,world=see.tow(best_ref,np.r_[dst['center'],dst['floor']]))
            x,off=resting(S0,S,d,b,note)if b is not None else(None,9.)
            if x is None:return dict(r,reason='placed without native end',steps=h.n)
            anew=(x,d);lost=[];continue
        raise Stop('attempts used')
    except NoView as e:return dict(r,reason='missing camera: '+str(e),steps=h.n)
    except Stop as e:return dict(r,reason='no candidate matches the name'if rejected and str(e).startswith('no unique source')else str(e),steps=h.n)
    except Done:return dict(r,reason='native end',steps=h.n)
def away(h):
    """Leave an object that already lies at its destination: up and back towards the robot, then wait for it to come to rest."""
    p,R=h.pose();h.up(min(1.40,p[2]+.12),'retreat',R);p=h.pose()[0];h.follow(np.array([max(.28,p[0]-.22),p[1]*.8,p[2]]),R,'retreat',tol=.03,slack=-20)
    for _ in range(12):h.tick(np.zeros(3),np.zeros(3),'rest')
def best_shift(best,p):
    """Keep the planned exit relative to where the hand really released."""
    return p-best['place']['p']
def refresh(h,grab,tag):
    S=see.Scene()
    for c,f in look(grab,tag):S.add(f,h.q,c)
    return S
