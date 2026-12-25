"""Objects into and out of an open enclosure (cabinet, fridge, freezer, oven, microwave): shelves measured in RGB-D,
grasps whose hand can also enter horizontally, straight entry over the front edge, release, straight exit.
Uses the hand, the router and the ordinary placement of pick.py. Inputs are the views, calibration and proprioception only.
Planning is limited by the number of motion checks (plan.WORK), never by a clock."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan,pick,look as looks
from pick import Stop,Done
CLOSED={'cabinet','fridge','freezer','microwave','toaster oven','dishwasher'}
G=.01;GX0,GX1,GY0,GY1=.20,1.40,-1.30,1.30;GN=(int(round((GX1-GX0)/G)),int(round((GY1-GY0)/G)))
def cell(p):return((p[:,0]-GX0)/G).astype(int),((p[:,1]-GY0)/G).astype(int)
def grid(p):
    m=np.zeros(GN,bool);i,j=cell(p);k=(i>=0)&(i<GN[0])&(j>=0)&(j<GN[1]);m[i[k],j[k]]=True;return m
def at(i,j):return np.stack((GX0+(np.asarray(i)+.5)*G,GY0+(np.asarray(j)+.5)*G),-1)
# ---------- shelves ----------
def shelves(S,kind,note):
    """Level surfaces with depth, width, something upright behind them, and free height. Wall cabinets lie well above the counter."""
    P,C,U=S.points();b=see.counter(P,U);k=(U>.95)&(P[:,2]>.35)&(P[:,2]<1.95)&(P[:,0]>.28)&(P[:,0]<1.35)&(abs(P[:,1])<1.25);Q=P[k];out=[]
    h,e=np.histogram(Q[:,2],np.arange(.35,1.96,.004));h=nd.uniform_filter1d(h.astype(float),3)*3;used=np.zeros(len(h),bool)
    for t in np.argsort(-h):
        if h[t]<90:break
        if used[max(0,t-6):t+7].any():continue
        used[t]=True;z=float(np.median(Q[abs(Q[:,2]-e[t]-.002)<.006][:,2]))
        if kind=='cabinet'and b is not None and z<b+.25:continue
        if b is not None and abs(z-b)<.02:continue
        m=nd.binary_closing(np.pad(grid(Q[abs(Q[:,2]-z)<.008]),8),iterations=4)[8:-8,8:-8];lab,n=nd.label(m)
        for s,sl in enumerate(nd.find_objects(lab),1):
            i,j=np.nonzero(lab==s);x=at(i,j)
            if len(i)*G*G<.018:continue
            f=float(np.quantile(x[:,0],.03))-G/2;q=np.quantile(x[:,1],[.01,.99]);y0,y1=float(q[0])-G/2,float(q[1])+G/2;r=float(np.quantile(x[:,0],.98))
            near=P[(P[:,1]>y0)&(P[:,1]<y1)&(P[:,0]>f+.10)&(P[:,2]>z+.05)&(P[:,2]<z+.45)];up=np.histogram(near[:,0],np.arange(f+.10,f+.80,.01))
            wall=float(up[1][up[0].argmax()]+.005)if len(near)>60 else r
            if up[0].max()>40:r=max(r,wall-.01)if wall<r+.12 else r
            if r-f<.13 or y1-y0<.14:continue
            # The board above shows its front edge or its level top. No reading means the visible wall height is all that is known.
            above=P[(P[:,1]>y0+.03)&(P[:,1]<y1-.03)&(P[:,0]>f-.05)&(P[:,0]<f+.06)&(P[:,2]>z+.16)&(P[:,2]<z+.60)];ceil=None
            if len(above)>25:
                hh,ee=np.histogram(above[:,2],np.arange(z+.16,z+.62,.01));w=[len(np.unique((above[(above[:,2]>=a)&(above[:,2]<a+.02)][:,1]/.02).astype(int)))for a in ee[:-1]]
                g=[a for a,c in zip(ee[:-1],w)if c*.02>.45*(y1-y0)]
                if g:ceil=float(g[0]-z)
            if len(near)<60 or(kind=='cabinet'and(y1-y0<.24 or(b is not None and z<b+.35))):continue
            twin=next((a for a in out if abs(a['z']-z)<.012 and abs(a['front']-f)<.06 and max(a['y0'],y0)-min(a['y1'],y1)<.30),None)      # one board, cut in two by what stands on it
            if twin:twin.update(front=max(f,twin['front']),back=max(r,twin['back']),wall=max(wall,twin['wall']),y0=min(y0,twin['y0']),y1=max(y1,twin['y1']),area=twin['area']+len(i)*G*G,clear=min([c for c in(ceil,twin['clear'])if c is not None],default=None));continue
            out.append(dict(z=z,front=f,back=r,y0=y0,y1=y1,area=float(len(i)*G*G),clear=ceil,wall=wall,seen=lab==s))
    out.sort(key=lambda a:a['z']);note['shelves']=[[round(a[k],3)if a[k]is not None else None for k in('z','front','back','y0','y1','clear')]for a in out];return out
def move_shelf(s,v0,v1):
    """The same shelf after the base has moved. Rotation is not expected and not supported."""
    d=see.tob(v1,see.tow(v0,np.array([[0.,0.,0.]])))[0];o=dict(s);o.pop('seen',None);o.update(front=s['front']+d[0],back=s['back']+d[0],wall=s['wall']+d[0],y0=s['y0']+d[1],y1=s['y1']+d[1])
    if 'near'in s:o['near']=s['near']+d[:2]
    return o
def parted(p,c):
    """Two things that touch in the pictures are one patch: a low one beside or before a tall one shows as two standing areas of different height. Returns masks."""
    one=[np.ones(len(p),bool)]
    if len(p)<80:return one
    u=np.floor((p[:,:2]-p[:,:2].min(0))/.007).astype(int);n=u.max(0)+1;f=u[:,0]*n[1]+u[:,1];t=np.full(n[0]*n[1],-9.);np.maximum.at(t,f,p[:,2]);z0=float(p[:,2].min());best=None
    v=t[t>-9];H=float(np.quantile(v,.97))-z0
    if H<.08:return one
    for cut in np.linspace(.35,.80,10)*H:
        a=((t>-9)&(t-z0<cut)).reshape(n);b=((t>-9)&(t-z0>=cut)).reshape(n);sets=[]
        for m in(a,b):
            l,k=nd.label(nd.binary_closing(np.pad(m,2),iterations=1)[2:-2,2:-2]|m,np.ones((3,3)))
            if not k:break
            j=1+int(np.argmax(nd.sum(m,l,range(1,k+1))));sets.append((l==j)&m)
        if len(sets)<2 or min(x.sum()for x in sets)<.22*(v>-9).sum():continue
        ka,kb=(x.ravel()[f]for x in sets)
        if min(ka.sum(),kb.sum())<35:continue
        A,B=p[ka],p[kb];gap=float(np.quantile(B[:,2],.95)-np.quantile(A[:,2],.95));d=float(np.linalg.norm(A[:,:2].mean(0)-B[:,:2].mean(0)));hue=float(np.linalg.norm(np.median(c[ka],0)-np.median(c[kb],0)))
        if gap<.030 or d<.036 or(hue<25 and d<.055):continue
        # the low one must stand by itself: its top is level over its area, no slope of one body
        tops=t[np.nonzero(sets[0].ravel())[0]];flat=float(np.std(tops))
        if flat>.020:continue
        q=gap+d+.0006*hue-2.*flat
        if best is None or q>best[0]:best=(q,ka,kb)
    if best is None:return one
    _,ka,kb=best;ca,cb=p[ka][:,:2].mean(0),p[kb][:,:2].mean(0);rest=~(ka|kb);near=np.linalg.norm(p[:,:2]-ca,axis=1)<np.linalg.norm(p[:,:2]-cb,axis=1);return[ka|(rest&near),kb|(rest&~near)]
def contents(S,sh,skip=()):
    """Separate things standing on one shelf, seen from the front."""
    P,C,U=S.points();top=min(.34,(sh['clear']or .36)-.01);k=(P[:,2]>sh['z']+.010)&(P[:,2]<sh['z']+top)&(P[:,0]>sh['front']-.02)&(P[:,0]<sh['back']-.018)&(P[:,1]>sh['y0']+.012)&(P[:,1]<sh['y1']-.012);out=[]
    i=np.nonzero(k)[0]
    if len(i)<10:return out
    m=grid(P[i]);lab,n=nd.label(nd.binary_closing(np.pad(m,3))[3:-3,3:-3]|m,np.ones((3,3)));a,c=cell(P[i]);l=lab[a.clip(0,GN[0]-1),c.clip(0,GN[1]-1)]
    for s in range(1,n+1):
        whole=i[l==s]
        for q in([whole[k]for k in parted(P[whole],C[whole])]if len(whole)>=20 else()):
            if len(q)<20:continue
            p=P[q];w=np.ptp(p,axis=0)
            if w[1]>.40 or w[2]<.012 or np.quantile(p[:,2],.04)>sh['z']+.075 or(w[1]<.013 and w[2]>.13)or(w[1]>.7*(sh['y1']-sh['y0'])and w[2]>.12):continue
            g=np.zeros(len(P),bool);g[q]=True;out.append(dict(pts=p,keep=~g,support=sh['z'],area=len(q),shelf=sh,rgb=C[q],lift=.02))
    return out
# ---------- which thing ----------
TALL={'wine':.28,'bottle':.20,'spray':.22,'ketchup':.19,'syrup':.19,'condiment':.18,'oil':.24,'milk':.22,'water':.20,'juice':.20,'soda':.12,'can':.11,'canned':.07,'shaker':.10,'paprika':.14,'pepper':.10,'salt':.10,'jar':.12,'jam':.075,'honey':.13,'mug':.10,'cup':.10,'glass':.12,
      'ladle':.05,'spatula':.03,'knife':.02,'spoon':.02,'whisk':.05,'skewer':.03,'bread':.08,'cereal':.26,'box':.18,'coffee':.12,'candle':.10,'bowl':.07}
LONG=set('ladle spatula knife spoon whisk skewer baguette cucumber carrot banana straw'.split())
def height(name):
    x=[TALL[w]for w in looks.words(name)if w in TALL];return x[0]if x else None
def shape(c,name):
    """Distance between the measured size and the usual size of the noun, 0 is typical. General vocabulary, no task list."""
    w=looks.words(name);h=float(np.quantile(c['pts'][:,2],.99)-c['support']);a,b=looks.extent(c['pts']);s=0.;t=height(name)
    if t is not None:s+=min(2.,abs(np.log(max(h,.01)/t))/.55)
    if any(x in LONG for x in w):s+=min(1.5,max(0.,(.16-a)/.05))
    elif a>.17 and a>3.*b:s+=.8            # a stick, but the noun is no long thing
    elif t is not None and t>=.085:s+=min(1.5,max(0.,(max(a,b)-.13)/.04))
    return s
def ask(S,c,noun,judge):
    """Yes minus no of the frozen model for crops of this thing in the views where it is really visible."""
    import names
    s=[];m0=np.median(c['pts'],0)[:2];clear=any(np.linalg.norm(g['c']-m0)<.05 for g in getattr(S,'ghosts',[]))
    for w in S.views[::-1]:
        if w['name']=='ghost':continue
        T,K=w['T'],w['K'];p=(see.tow(S.ref,c['pts'])-T[:3,3])@T[:3,:3];p=p[p[:,2]>.05]
        if len(p)<15:continue
        uv=p@K.T;uv=uv[:,:2]/uv[:,2:];h,q=w['depth'].shape;k=((uv>1)&(uv<[q-2,h-2])).all(1)
        if k.mean()<.8:continue
        a=uv[k].round().astype(int);vis=w['depth'][a[:,1],a[:,0]]>p[k,2]-.02 if clear else abs(w['depth'][a[:,1],a[:,0]]-p[k,2])<.02
        if vis.mean()<.45:continue
        s.append(float(judge(names.crop(w['rgb'],uv[k][vis],224,2.,30),[noun],'score')[0]))
        if len(s)>=2:break
    return float(np.mean(s))if s else None
def pick_one(S,cands,noun,judge,note):
    """Model answer and usual size together. A lone thing is taken unless its size contradicts the noun badly."""
    if not cands:return None
    glass=lambda c:any(np.linalg.norm(g['c']-np.median(c['pts'],0)[:2])<.05 for g in getattr(S,'ghosts',[]));see_through=[glass(c)for c in cands]
    sz=[min(.6,shape(c,noun))if g else shape(c,noun)for c,g in zip(cands,see_through)];col=[looks.score(c,noun)if len(c.get('rgb',[]))else None for c in cands];m=[None]*len(cands)
    if len(cands)>1 and judge is not None:
        try:m=[ask(S,c,noun,judge)for c in cands]
        except(RuntimeError,OSError,ValueError)as e:note['judge_error']=repr(e)[:100]
    far=[max(0.,abs(float(np.median(c['pts'][:,1])))-.30)+max(0.,float(np.median(c['pts'][:,0]))-.62)for c in cands]      # the robot stands before its work place
    t=[-1.2*s-2.*f+(2.*(c-.5)if c is not None else 0.)+(np.clip(a,-8,8)/2.5 if a is not None else -.5)for s,c,a,f in zip(sz,col,m,far)]
    if any(see_through)and not all(see_through)and set(looks.words(noun))&{'honey','water','glass','oil','vinegar'}:t=[x+(.7 if g else 0.)for x,g in zip(t,see_through)]      # things that are usually sold in clear glass or plastic
    note.setdefault('which',[]).append(dict(noun=noun,at=[np.median(c['pts'],0).round(3).tolist()for c in cands],top=[round(float(np.quantile(c['pts'][:,2],.99)-c['support']),3)for c in cands],size=np.round(sz,2).tolist(),look=[None if x is None else round(x,2)for x in col],model=[None if x is None else round(x,2)for x in m],total=np.round(t,2).tolist()))
    k=int(np.argmax(t));return cands[k]if len(cands)>1 or sz[0]<1.9 else None
def vivid(C):
    """Only pixels with a clear colour, thinned, so a grey or clear container does not hide what is in it."""
    C=np.asarray(C,float);k=np.ptp(C,axis=1)>.28*np.maximum(C.max(1),40);C=C[k];return C[::1+len(C)//400]if len(C)>=8 else C[:0]
def pick_vessel(S,cands,leg,judge,note):
    """Containers are told apart by the usual colour of what the sentence says they hold, then by the model."""
    if not cands:return None
    h=leg.get('holds')or[];col=[float(np.mean([looks.colour(vivid(c['rgb']),x)or 0. for x in h]))if h else 0. for c in cands];m=[None]*len(cands);noun='container with '+' and '.join(h)if h else leg['item']
    if len(cands)>1 and judge is not None:
        try:m=[ask(S,c,noun,judge)for c in cands]
        except(RuntimeError,OSError,ValueError)as e:note['judge_error']=repr(e)[:100]
    t=[2*a+(np.clip(b,-8,8)/3. if b is not None else 0.)-2*max(0.,abs(float(np.median(c['pts'][:,1])))-.45)for a,b,c in zip(col,m,cands)];note.setdefault('which',[]).append(dict(noun=noun,at=[np.median(c['pts'],0).round(3).tolist()for c in cands],look=np.round(col,2).tolist(),model=[None if x is None else round(x,2)for x in m]));c=cands[int(np.argmax(t))];c['vessel']=True;return c
def on_counter(S,note,leg):
    """Loose things on the counter, each a small blob, nearest reachable first."""
    P,C,U=S.points();b=see.counter(P,U);note['counter']=b;vessel=is_vessel(leg['item'])
    if b is None:return[]
    H,U2,_=S.bev(b+.40);out=[];fr=see.front(H,b)
    for m in see.blobs(H,b,.008,.36,14):
        i,j=np.nonzero(m);x=see.xy(i,j)
        if max(np.ptp(i),np.ptp(j))*see.CELL>.40 or x[:,0].max()>.98 or x[:,0].min()<fr-.03 or abs(np.median(x[:,1]))>.85:continue
        k=pick.cells_to_points(P,m,b+.005,b+.36,1);p=P[k]
        if len(p)<25:continue
        a,w=looks.extent(p)
        if(w>.12 or a>.34)if not vessel else not(.07<w<.30 and np.quantile(p[:,2],.97)-b<.16):continue               # cannot be held from any side, or is no open container
        out.append(dict(pts=p,keep=~k,support=b,area=int(m.sum()),rgb=C[k]))
    for a,r in leg.get('_done',[]):a=see.tob(S.ref,np.r_[a,0.])[:2];out=[x for x in out if np.linalg.norm(np.median(x['pts'],0)[:2]-a)>r]
    note['loose']=[[*np.median(x['pts'],0).round(3).tolist(),x['area']]for x in out];return out
# ---------- routes over a front edge ----------
def enter(r,q,p0,R0,p1,R1,opening,load,edge,raised=.018,lift=0.):
    """Turn and rise in front of the enclosure, then go straight in. edge is the x of the front edge."""
    x1=load[1]if load is not None else None;ahead=0.
    if load is not None:
        c=np.array(np.meshgrid(*zip(*load[:2]))).reshape(3,-1).T@load[2].T@R1.T;ahead=float(c[:,0].max())
    zc=p1[2]+(raised if load is not None else 0.);notes=[];s0=p0+[0,0,lift];top=max(s0[2],zc);X=[]
    for gap in(.025,.0,-.03):
        x=min(edge-gap-ahead,p1[0]-.04)
        if x>.20 and all(abs(x-y)>.01 for y in X):X.append(x)
    if not X:X=[max(.21,edge-.025-ahead)]
    for xp in X:
        pre=np.r_[xp,p1[1],zc];x0=min(xp,max(.26,min(s0[0],.42)));W=[[(np.r_[x0,s0[1],s0[2]],R0),(np.r_[x0,(s0[1]+p1[1])/2,(s0[2]+zc)/2],Rot.from_rotvec(Rot.from_matrix(R1@R0.T).as_rotvec()/2).as_matrix()@R0),(pre,R1)],
             [(np.r_[x0,s0[1],top],R0),(np.r_[x0,p1[1],top],R1),(pre,R1)],[(np.r_[s0[:2],top],R0),(pre,R1)]]
        for k,way in enumerate(W):
            pts=([(s0,R0)]if lift else[])+way+[(np.r_[p1[:2],zc],R1),(p1,R1)];o=[];last=(p0,R0)
            for x in pts:
                if np.linalg.norm(x[0]-last[0])>.004 or Rot.from_matrix(x[1]@last[1].T).magnitude()>.03:o.append(x);last=x
            a,Ra,qq=p0,R0,q;ok=True
            for i,(b,Rb)in enumerate(o):
                qn,why,f,l=r.leg(qq,a,Ra,b,Rb,opening,None if(i==0 and lift)else load,near=i>=len(o)-1,freed=i==0)
                if qn is None:notes.append((round(xp,2),k,i,why,round(f,2)));ok=False;break
                a,Ra,qq=b,Rb,qn
            if ok:return dict(way=o,q=qq,z=float(max(x[0][2]for x in o)),limit=0.),notes
    return None,notes
def payload(X,p,R):
    """Tight upright box around the held points, given relative to the hand: (low, high, axes in the hand frame)."""
    q=X[:,:2]-X[:,:2].mean(0);best=None
    for a in np.arange(0,np.pi/2,.13):
        c,s=np.cos(a),np.sin(a);e=np.ptp(q@np.array([[c,-s],[s,c]]),axis=0)
        if best is None or e.prod()<best[0]:best=(e.prod(),a)
    Q=R.T@Rot.from_euler('z',best[1]).as_matrix();L=(X-p)@R@Q;return L.min(0)-.003,L.max(0)+.003,Q
def turned(R):
    """Hand orientations that keep the payload as it is, turned so the palm faces into the enclosure; then the same tipped forward."""
    f=R[:2,2];n=np.hypot(*f);out=[]
    for a in(0.,.35,-.35,.7,-.7):
        if n>.25:base=[a-np.arctan2(f[1],f[0])]
        else:       # a vertical grasp has no heading: use the pad axis across the opening, both ways round
            w=np.arctan2(R[1,0],R[0,0]);base=[a+np.pi/2-w,a-np.pi/2-w]
        for d in base:
            d=(d+np.pi)%(2*np.pi)-np.pi;out.append((abs(a)+.15*abs(d),d,a))
    return sorted(out)
def slots(P,sh,B,note=None):
    """Free places for a payload box B=(lo,hi) around the grasp point, best first. Front of the shelf, clear of what stands there."""
    near=sh.get('near');need=(B[0][:2]-.010,B[1][:2]+.010);H=B[1][2]-B[0][2];k=(P[:,2]>sh['z']+.012)&(P[:,2]<sh['z']+H+.03)&(P[:,0]>sh['front']-.06)&(P[:,0]<sh['back']+.03);O=P[k][:,:2];out=[];w=(B[0]+B[1])/2
    for y in np.arange(sh['y0']+.012,sh['y1']-.012-(B[1][1]-B[0][1]),.02):
        for m in(.045,.02,.08,.12,.17,.0):
            c=np.array([sh['front']+m-B[0][0],y-B[0][1]])
            if c[0]+B[1][0]>sh['back']-.004 and m>.0:continue
            if c[0]+B[1][0]>sh['back']+.0:continue
            if((O>c+need[0])&(O<c+need[1])).all(1).sum()>1:continue
            mid=c+w[:2];cost=1.2*abs(m-.045)+(.8*np.linalg.norm(mid-near)+(9 if np.linalg.norm(mid-near)>.125 else 0)if near is not None else .5*abs(mid[1]-.0)+.0)
            o=O[(abs(O-mid)<.25).all(1)];g=np.sqrt(((o-mid)**2).sum(1)).min()if len(o)else .25;cost+=.4*max(0.,.12-g)
            if cost<9:out.append((cost,c))
    out.sort(key=lambda a:a[0]);keep=[]
    for a,c in out:
        if all(np.linalg.norm(c-b)>.035 for b in keep):keep.append(c)
        if len(keep)>=8:break
    return keep
def puts_in(r,q,g,R,p0,src,sh,d,cap=6,tip=True,lift=.07):
    """Release pose on the shelf plus straight entry and exit, for the payload as held (hand pose p0,R). sh and src are in the frame of S, d is the base shift."""
    low=src['pts'].copy();low[:,2]=src['support']-src.get('hidden',0.);X=np.vstack((src['pts'],low));L=(X-g['p'])@R;load=payload(X,g['p'],R)
    s=dict(sh);D=d[:2];s.update(front=sh['front']-D[0],back=sh['back']-D[0],y0=sh['y0']-D[1],y1=sh['y1']-D[1])
    if 'near'in sh:s['near']=sh['near']-D
    a,b=looks.extent(src['pts']);tall=float(np.ptp(X[:,2]));stand=tall>.8*b and tall>.05;why=[];tried=0;w=max(.02,g['width'])
    goals=[]
    for pitch in(0.,)if src.get('vessel')or not tip else(0.,.25)if stand else(0.,.35,.7):
        for _,dy,az in turned(R):
            R1=Rot.from_rotvec(-pitch*np.array([-np.sin(az),np.cos(az),0.])).as_matrix()@Rot.from_rotvec([0,0,dy]).as_matrix()@R
            if R1[0,2]<.30:continue
            Y=L@R1.T;B=(Y.min(0),Y.max(0))
            free=.10 if s['clear']is None else s['clear']-(B[1][2]-B[0][2])
            if free<.010:why.append('too high');continue
            drop,up=min(.012,.28*free),min(.018,.32*free)
            for n,c in enumerate(slots(r.P,s,B)):
                if hand_low(np.r_[c,s['z']-B[0][2]+drop],R1,s['front']-.01,w)<s['z']+.004:why.append('hand low');continue
                goals.append((n+(30 if stand else 3)*pitch+abs(az)*3,np.r_[c,s['z']-B[0][2]+drop],R1,pitch,B,drop,up))
    if not goals:return None,why or['no slot']
    lost={};goals.sort(key=lambda a:a[0]);bad=r.ends(q,[(a[1],a[2],w)for a in goals]);why+=[b for b in bad if b]
    for (_,p1,R1,pitch,B,drop,up),b in zip(goals,bad):
        if b or lost.get(R1.tobytes(),0)>=2:continue      # another heading instead of a third neighbour of a blocked one
        r.wide=min(.008,.4*up+.001);way,n=enter(r,q,p0,R,p1,R1,w,load,s['front'],raised=up,lift=lift);r.wide=.008;tried+=1
        if way is None:
            why.append(('way',n[-1][2:]if n else None));lost[R1.tobytes()]=lost.get(R1.tobytes(),0)+1
            if tried>=cap:return None,why
            continue
        for back in(.24,.20,.16):
            u=np.r_[max(.24,p1[0]-back),p1[1],p1[2]+min(.012,up)]
            if r.leg(way['q'],p1,R1,u,R1,plan.OPEN,tolerate=6,freed=True)[0]is not None:return dict(way=way,p=p1,R=R1,exit=u,drop=drop,pitch=pitch,shelf=[float(p1[0]+B[0][0]-s['front']),float(p1[0]+B[1][0]-s['back'])]),None
        why.append('exit')
    return None,why
def short(why):
    from collections import Counter
    return[[str(k),n]for k,n in Counter(map(str,why)).most_common(6)]
WORK=26000
PLACES=[(x,y)for x in(0.,-.08,-.16,-.24)for y in np.arange(-1.32,1.33,.12)]
def nearby(src,off):a=np.median(src['pts'],0)[:2]-off;return .26<a[0]<.90 and np.hypot(*a)<.92
def hand_low(p,R,front=-9.,opening=plan.OPEN):
    """Lowest point of the hand and the flange behind it that lies beyond the front edge. The surface under a thing is hidden from view, so it is tested as a plane."""
    c=[np.array(np.meshgrid(*zip(lo,hi))).reshape(3,-1).T for lo,hi in arm.hand_parts(opening)];a=np.linspace(0,2*np.pi,12,endpoint=False)
    c+=[np.c_[.05*np.cos(a),.05*np.sin(a),np.full(12,z)]for z in(-.13,-.20)];x=np.concatenate(c)@R.T+p;x=x[x[:,0]>front]
    return float(x[:,2].min())if len(x)else 9.
def solid(X,Q):
    """Widths again on the filled outline: a box shows two faces only, and a thin slice of these says nothing about what stands between the fingers."""
    from scipy.spatial import Delaunay
    F=X[:,:2];lo,hi=F.min(0),F.max(0);g=np.stack(np.meshgrid(np.arange(lo[0],hi[0]+.004,.004),np.arange(lo[1],hi[1]+.004,.004),indexing='ij'),-1).reshape(-1,2)
    try:g=g[Delaunay(F).find_simplex(g)>=0]
    except Exception:return Q
    if len(g)<12:return Q
    out=[]
    for q in Q:
        a=np.array([np.cos(q['yaw']),np.sin(q['yaw'])]);f=q['R'][:2,2]/max(1e-6,np.linalg.norm(q['R'][:2,2]));d=g-q['p'][:2];x,s=d@a,d@f;near=abs(s)<.013;ahead=s<.013
        if near.sum()<4 or np.ptp(x[near])>.072:continue
        v0,v1=x[abs(s+.007)<.004],x[abs(s-.007)<.004]
        if len(v0)<2 or len(v1)<2:continue                                  # the pads need flanks over their whole length
        skew=abs(np.ptp(v0)-np.ptp(v1))+abs(v0.max()+v0.min()-v1.max()-v1.min())/2
        mid=(x[near].max()+x[near].min())/2;w=float(np.ptp(x[near]))+.004
        if abs(x[ahead]-mid).max()>.0385:continue
        q=dict(q,p=q['p']+np.r_[a*mid,0.],width=w,score=q['score']-1.2*(w-q['width'])/.08-40.*max(0.,skew-.004));out.append(q)
    e,V=np.linalg.eigh(np.cov(g.T))
    if e[1]>2.25*e[0]:out=[q for q in out if abs(np.array([np.cos(q['yaw']),np.sin(q['yaw'])])@V[:,0])>.90]or out          # a long outline is held across, square to its long sides
    if out:
        w0=min(q['width']for q in out)
        for q in out:q['score']-=.9*min(1.5,q['width']/max(.012,w0)-1.)-9.*max(0.,float(np.linalg.norm(q['p'][:2]-(lo+hi)/2))-.012)          # near its middle, or it swings in the hand and slips
        out.sort(key=lambda q:-q['score'])
    return out or Q                                                    # too wide for the hand: held by its wall or its handle, as measured
def grasp_list(src,P,level,note):
    """Grasps for a thing on the counter (level False) or on a shelf (level True). Forward leaning ones first, because the hand must look into the enclosure."""
    scene=P[src['keep']]
    if src.get('vessel'):Q=rims(src,plan.thin(scene,.006));note['grasps']=len(Q);return Q
    t=(1.05,1.3,.8,1.5,.55)if level else(.8,1.05,.55,1.25,.35,-.35,0.,-.7,-1.);Q=plan.grasps(src['pts'],src['support'],plan.thin(scene,.006),tilts=t,yaws=18 if level else 12,middle=True);Q=[g for g in Q if sum(g['hit'])<=2 and(not level or(abs(g['yaw']-np.pi/2)<.75 and g['tilt']>0))]
    if level:Q=solid(src['pts'],Q)
    edge=src['shelf']['front']if level else -9.;k=len(Q);Q=[g for g in Q if hand_low(g['p'],g['R'],edge)>src['support']+.004];note['too_low']=k-len(Q)
    slim=looks.extent(src['pts'])[1]
    if slim>.020:Q=[g for g in Q if g['width']>(.30 if slim>.07 else .55)*slim]or Q      # held by its body, not by an edge
    best={}
    for g in Q:best.setdefault((round(g['yaw'],2),round(g['tilt'],2)),g)
    note['grasps']=len(Q);return sorted(best.values(),key=lambda g:-g['score']-.9*min(.9,g['R'][0,2])*(not level))
def is_vessel(item):return bool(__import__('re').search(r'\b(container|bowl|basket|tray|tupperware)\b',item))
def rims(src,scene):
    """Pinches of one upright wall of an open container, the wall between the pads, the hand leaning forward."""
    X=src['pts'];top=float(np.quantile(X[:,2],.97));m=X[:,:2].mean(0);q=X[:,:2]-m;best=None;out=[]
    for a in np.arange(0,np.pi/2,.06):
        e=np.ptp(np.quantile(q@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]),[.01,.99],axis=0),axis=0)
        if best is None or e.prod()<best[0]:best=(e.prod(),a)
    for k in range(4):
        a=best[1]+k*np.pi/2;n=np.array([np.cos(a),np.sin(a)]);s=q@n;u=np.array([-n[1],n[0]]);v=q@u;edge=float(np.quantile(s,.985));w=(s>edge-.016)&(X[:,2]>top-.03)
        if w.sum()<8:continue
        lo,hi=np.quantile(v[w],[.05,.95]);wall=float(np.median(s[w]))
        for f in(.5,.3,.7,.15,.85):
            for tilt in(.55,.8,.35,1.05,-.55,-.8,0.):
                R=plan.frame(a%np.pi,tilt);t=lo+f*(hi-lo);p=np.r_[m+n*wall+u*t,top-.016]
                if R[0,2]<-.05 or hand_low(p,R)<src['support']+.004:continue
                hit=plan.touching(scene,p,R,plan.OPEN,.003,.004,.04);food=plan.touching(X,p,R,plan.OPEN,.0,.0)
                if sum(hit)>2 or food[0]>3 or food[1]+food[2]>6:continue
                out.append(dict(p=p,R=R,width=.012,hit=hit,score=float(1.2*min(.9,R[0,2])-5.*(p[0]-m[0])-.3*abs(f-.5)),yaw=float(a%np.pi)+.001*k,tilt=float(tilt)+.0001*f,under=float(p[2]-src['support']),top=.016))
    out.sort(key=lambda g:-g['score']);return out[:60]
def options_in(src,P,shs,q,p0,R0,z0,note,limit=14):
    """A grasp on the counter that also has a place on a shelf, each with its own base place."""
    t=plan.WORK[0];scene=P[src['keep']];Q=grasp_list(src,P,False,note);note['why']=[];tally={}
    def tell(k):tally[k]=tally.get(k,0)+1
    routers={}
    def router(d):
        k=(round(d[0],3),round(d[1],3))
        if k not in routers:routers[k]=plan.Router(scene-d,z0,q)
        return routers[k]
    hold={};fail=[]
    for off in pick.offsets(None):
        if not nearby(src,np.array(off)):continue
        d=np.array([off[0],off[1],0.]);r=router(d);n=0
        for gi,g in enumerate(Q):
            if plan.WORK[0]-t>WORK:note['work']=1;note['tally']=tally;note['no_place']=short(fail);return None
            if hold.get(gi)=='none':continue
            first=plan.nearest(g['R'],R0)
            for R in(first,first@np.diag([-1.,-1.,1.])):
                if sum(plan.touching(r.P,g['p']-d,R,plan.OPEN,.001,.002))>4:tell('hand');continue
                bad=r.end(q,g['p']-d,R,plan.OPEN)or r.end(q,g['p']-d+[0,0,.07],R,max(.02,g['width']))
                if bad:tell(bad);continue
                key=(gi,R[0,0]>0)
                if key not in hold:      # does this grasp have any place on a shelf, from any base place?
                    hold[key]=None
                    for sh in shs:
                        for at_ in sorted(PLACES,key=lambda a:abs(a[1]-np.clip(off[1],sh['y0']+min(.16,.5*(sh['y1']-sh['y0'])),sh['y1']-min(.16,.5*(sh['y1']-sh['y0']))))+1.2*abs(a[0]-off[0]))[:10]:
                            e=np.array([at_[0],at_[1],0.])
                            if not(-.62<(sh['y0']+sh['y1'])/2-e[1]<.62 or sh['y0']<e[1]<sh['y1']):continue
                            put,why=puts_in(router(e),arm.START,g,R,np.r_[.30,0.,max(1.32,sh['z']-.05)],src,sh,e,cap=2,lift=0.)
                            if put is not None:hold[key]=dict(sh=sh,off=at_,put=put);break
                            fail.extend(why)
                            if plan.WORK[0]-t>WORK:break
                        if hold[key]:break
                if not hold[key]:
                    tell('no place')
                    if len(fail)>30 and set(map(str,fail))=={'too high'}:note.update(tally=tally,no_place=short(fail));return None
                    continue
                n+=1;way,why=r.go(q,p0,R0,g['p']-d,R,plan.OPEN,vertical=False)
                if way is None:tell('pick route');note['last_pick']=why[:4];continue
                note['tally']=tally;h=hold[key];note['to']=dict(shelf=round(h['sh']['z'],3),off=h['off'],pitch=h['put']['pitch'],at=h['put']['p'].round(3).tolist());return dict(g=g,R=R,way=way,off=off,place=None,to=h)
            if n>=limit:break
    note['tally']=tally;note['no_place']=short(fail);return None
def rounded(X,P):
    """Only the front of a small thing on a shelf is seen, and its median lies near the front. A compact one is completed to a body as deep as it is wide, so the hand closes round its middle."""
    m=np.median(X[:,:2],0);u=m/np.linalg.norm(m);t=np.array([-u[1],u[0]]);a,b=X[:,:2]@u,X[:,:2]@t;w=float(np.ptp(np.quantile(b,[.01,.99])));f=float(np.quantile(a,.02));d=float(np.quantile(a,.98))-f
    if not .025<w<.095 or d>.92*w:return X
    c=f+w/2;Y=X.copy();Y[:,:2]=Y[:,:2]+(2*(c-a))[:,None]*u;Y=Y[(Y[:,:2]@u)>f+d];return np.vstack((X,Y))
def ahead(P,note):
    """Base shifts towards the counter, only as far as the measured gap in front of the base allows."""
    k=(abs(P[:,1])<.55)&(P[:,2]>.35)&(P[:,2]<1.0)&(P[:,0]>-.12)
    if k.sum()<200:return[]
    f=min(.08,float(np.quantile(P[k][:,0],.01))-.075);note['ahead']=round(f,3)
    return[]if f<.03 else[(round(x,3),y)for x in sorted({f,f/2})for y in(0.,.12,-.12,.24,-.24)]
def options_out(src,P,q,p0,R0,z0,note):
    """A grasp on a shelf reached over the front edge, with a straight way out for the payload."""
    t=plan.WORK[0];scene=P[src['keep']];sh=src['shelf'];tally={};note['why']=[]
    def tell(k):tally[k]=tally.get(k,0)+1
    whole=dict(src,pts=rounded(src['pts'],P))
    for deep in(1,0):
        Q=grasp_list(whole,P,True,note)
        for off in[a for a in sorted(pick.offsets(None)+ahead(P,note),key=lambda a:np.hypot(*a))if abs(a[1])<=.60 and nearby(src,np.array(a))]:
            d=np.array([off[0],off[1],0.]);r=plan.Router(scene-d,z0,q)
            for g in Q:
                if plan.WORK[0]-t>WORK//4:note['tally']=tally;note['work']=1;return None
                for R in(g['R'],g['R']@np.diag([-1.,-1.,1.])):
                    p=g['p']-d
                    if sum(plan.touching(r.P,p,R,plan.OPEN,.001,.002))>4:tell('hand');continue
                    bad=r.end(q,p,R,plan.OPEN)
                    if bad:tell(bad);continue
                    way,why=enter(r,q,p0,R0,p,R,plan.OPEN,None,sh['front']-d[0])
                    if way is None:tell('in');note['last_in']=why[:4];continue
                    w=max(.02,g['width']);low=src['pts'].copy();low[:,2]=src['support'];load=payload(np.vstack((src['pts'],low)),g['p'],R);c=(np.vstack((src['pts'],low))-g['p'])[:,0].max();x=max(.24,min(p[0]-.02,sh['front']-d[0]-c-.02));out=[]
                    for up in(.025,.012,.045):
                        a=p+[0,0,up];qa,why1,_,_=r.leg(way['q'],p,R,a,R,w,None,freed=True)
                        if qa is None:tell('up '+why1);continue
                        b=np.r_[x,a[1:]];qb,why2,_,_=r.leg(qa,a,R,b,R,w,load,freed=True)
                        if qb is None:tell('out '+why2);continue
                        out=[(a,R),(b,R)];break
                    if not out:continue
                    note['tally']=tally;return dict(g=g,R=R,way=way,off=off,place=None,out=out)
    note['tally']=tally;return None
# ---------- one transfer ----------
def find(S,leg,note,judge,placed=False):
    """(source, shelves to try). The enclosure may be on either side of the transfer."""
    kind=leg['destination'].split()[-1]if leg['destination'].startswith('beside in')else leg['destination'];src=None;shs=[]
    if leg['source']in CLOSED:
        import ghost
        at_=shelves(S,leg['source'],note);ghost.add(S,at_,note);c=[x for s in at_ for x in contents(S,s)if see_near(x)];note['inside']=[[*np.median(x['pts'],0).round(3).tolist(),x['area']]for x in c];src=pick_one(S,c,leg['item'],judge,note)
    elif not placed and is_vessel(leg['item']):src=pick_vessel(S,on_counter(S,note,leg),leg,judge,note)
    elif not placed:src=pick_one(S,on_counter(S,note,leg),leg['item'],judge,note)
    if kind in CLOSED:
        shs=[s for s in shelves(S,kind,note)if s['z']<1.80 and s['z']>.55]
        if leg.get('rank')is not None and shs:shs=shs[leg['rank']:][:1]if len(shs)>=2 else[]      # counted among the levels that are seen
        if leg['destination'].startswith('beside in')and shs:
            c=[x for s in shs for x in contents(S,s)if all(np.linalg.norm(np.median(x['pts'],0)[:2]-see.tob(S.ref,np.r_[a,0.])[:2])>.05 for a,_ in leg.get('_done_in',[]))];x=pick_one(S,c,leg['item'],judge,note)
            if x is None:return src,[]
            s=dict(x['shelf']);p=np.median(x['pts'],0)[:2];s['near']=np.array([p[0]+.015,p[1]]);note['near']=s['near'].round(3).tolist();shs=[s]
        shs.sort(key=lambda s:abs(s['z']-1.35)+.3*abs((s['y0']+s['y1'])/2)-.5*min(.3,s['y1']-s['y0']))
    return src,shs
def see_near(x):p=np.median(x['pts'],0);return p[0]<1.15 and abs(p[1])<.95
def transfer(leg,h,v,grab,judge=None):
    """leg: item, source, destination. h: the episode's hand. At least one side is an enclosure."""
    r=dict(leg=leg,log=h.log,tries=[],stage='parse');begin=h.n;to_shelf=leg['destination'].split()[-1]in CLOSED;fromin=leg['source']in CLOSED;looked=0;h.current=r
    def more(S,note):
        nonlocal looked
        while looked<4:
            looked+=1
            if pick.survey(S,h,grab,looked-1 if looked<3 else looked-1,note,leg):return True
        return False
    try:
        S=see.Scene();S.add(v,h.q,'left');pick.seen(S,h,grab,'start',('right',));grabs=0
        for attempt in range(8):
            note={};r['tries'].append(note);S.rebase(h.s);src,shs=find(S,leg,note,judge)
            if src is None or(to_shelf and not shs):
                if not more(S,note):raise Stop('no unique source'if src is None else'no shelf')
                continue
            if grabs>=3:raise Stop('attempts used')
            h.settle();h.close=0.;p,R=h.pose();P=S.points()[0];z0=h.s['base'][2]
            best=options_out(src,P,h.q,p,R,z0,note)if fromin else options_in(src,P,shs,h.q,p,R,z0,note)
            if best is None:
                if not more(S,note):raise Stop('no reachable clear route')
                continue
            for k in range(3):
                if np.hypot(*best['off'])<.012:break
                if k==2:raise Stop('base shift not sufficient')
                note.setdefault('drove',[]).append(list(best['off']));slide(h,best['off'],'base');pick.seen(S,h,grab,'moved%d%d'%(attempt,k));S.rebase(h.s);n2=note['after%d'%k]={};src,shs=find(S,leg,n2,judge)
                if src is None or(to_shelf and not shs):raise Stop('lost after base shift')
                p,R=h.pose();P=S.points()[0];best=options_out(src,P,h.q,p,R,z0,n2)if fromin else options_in(src,P,shs,h.q,p,R,z0,n2)
                if best is None:raise Stop('no route after base shift')
            g=best['g'];r['took']=see.tow(h.s,g['p']);note.update(grasp=dict(p=g['p'].round(3).tolist(),width=round(g['width'],3),yaw=round(g['yaw'],2),tilt=g['tilt'],off=list(best['off'])));r['stage']='pick';grabs+=1;ok=True;W=best['way']['way']
            for i,(a,A)in enumerate(W):
                last=i==len(W)-1;ok=h.follow(a,A,'descend'if last else'approach',tol=.005 if last else .015,cap=.022 if last else .035)
                if not ok and not last:raise Stop('approach stalled')
            if not ok and h.log[-1]['error_mm']>20:
                for a,A in W[-2::-1][:2]:h.follow(a,A,'back out',tol=.02)
                S=pick.refresh(h,grab,'retry%d'%attempt);continue
            spot=(h.s['base'][:2].copy(),*h.pose());h.grip(1,18,'close');held=h.gap();note['held_mm']=round(1000*held,1);good=held>(.0012 if src.get('vessel')else max(.004,min(.0085,.35*g['width'])));lim=max(.001 if src.get('vessel')else .0035,.5*held);lift=best['out']if fromin else[(g['p']+[0,0,.10],best['R'])]
            if good:
                try:
                    for a,A in lift:h.follow(a,A,'lift',tol=.015,cap=.025,hold=lim)
                    good=h.gap()>lim
                except Stop as e:
                    if str(e)!='slipped':raise
                    good=False
            if good and not fromin:
                S2=see.Scene();pick.seen(S2,h,grab,'lift%d'%attempt,hold=True);Q=S2.points()[0];m0=np.median(src['pts'],0);left=(np.linalg.norm(Q[:,:2]-m0[:2],axis=1)<.02)&(abs(Q[:,2]-src['pts'][:,2].max())<.008);note['remaining']=int(left.sum());good=left.sum()<6
            if not good:
                note['failed']='not held';h.grip(0,12,'reopen');p,R=h.pose()
                if fromin:h.follow(np.r_[max(.26,p[0]-.18),p[1:]],R,'back out',tol=.02)
                else:h.follow(np.r_[p[:2],max(p[2],best['way']['z'])],R,'rise',tol=.02)
                S=pick.refresh(h,grab,'retry%d'%attempt);continue
            r['stage']='place';lim=max(.0009 if src.get('vessel')else .0035,.45*held)
            # Static scene: everything measured before, without the thing now in the hand.
            world=[see.tow(S.ref,P[src['keep']])]
            try:
                if to_shelf:place_in(h,S,src,shs,best,world[0],lim,note,grab,attempt,leg,r)
                else:place_out(h,S,src,best,world[0],lim,note,grab,attempt,leg,r)
            except Stop as e:
                if str(e).startswith('no ')and h.gap()>lim and not fromin:give_back(h,spot,lim,note)
                raise
            return dict(r,reason='placed',steps=h.n-begin)
        raise Stop('attempts used')
    except Stop as e:return dict(r,reason=str(e),steps=h.n-begin)
def without(P,X,p,R,m=.015):
    """Scene points without the thing in the hand, which the new views show at its new place."""
    lo,hi,Q=payload(X,p,R);L=(P-p)@R@Q;return P[~((L>lo-m)&(L<hi+m)).all(1)]
def give_back(h,spot,lim,note):
    """Nowhere to put it: return it to the place it was taken from, so another attempt can start afresh."""
    b,p,A=spot;q,_=h.pose();h.follow(np.r_[.30,q[1]*.5,max(1.24,min(q[2],1.32))],A,'give back',tol=.03,hold=lim);slide(h,see.tob(h.s,np.r_[b,0.])[:2],'give back base',lim)
    h.follow(p+[0,0,.12],A,'give back over',tol=.02,hold=lim);ok=h.follow(p+[0,0,.004],A,'give back down',tol=.008,cap=.02,hold=lim);h.grip(0,12,'give back open');h.follow(p+[0,0,.14],A,'give back up',tol=.02);note['gave_back']=bool(ok)
def held_points(src,g,R,h):
    """The payload where it is now, as measured before the grasp and carried rigidly."""
    p,A=h.pose();return(src['pts']-g['p'])@R@A.T+p,p,A
def place_in(h,S,src,shs,best,world,lim,note,grab,attempt,leg,r):
    g,R=best['g'],best['R'];ref=dict(S.ref);p,A=h.pose();order=[best['to']['sh']]+[s for s in shs if s is not best['to']['sh']];goal=see.tow(h.s,np.r_[best['to']['off'],0.])[:2]
    h.follow(np.r_[min(p[0],.34),p[1],max(p[2],1.20)],A,'carry in',tol=.02,cap=.03,hold=lim);p,A=h.pose();h.follow(np.r_[.30,0.,max(p[2],1.32)],A,'carry up',tol=.02,cap=.03,hold=lim);T=see.Scene();why={};off=see.tob(h.s,np.r_[goal,0.])[:2]
    for k in range(4):
        if np.hypot(*off)>.012:slide(h,off,'carry base',lim)
        if h.gap()<lim:raise Stop('dropped')
        pick.seen(T,h,grab,'near%d%d'%(attempt,k),hold=True);T.rebase(h.s);P=np.concatenate((see.tob(h.s,world),T.points()[0]));h.settle();X,p,A=held_points(src,g,R,h);P=without(P,X,p,A);z=p[2]+src['support']-g['p'][2]
        x=dict(src,pts=X,support=z);t=plan.WORK[0];put=None
        for sh in order:
            s=move_shelf(sh,ref,h.s)
            for at_ in[(0.,0.),(0.,.06),(0.,-.06),(-.08,0.),(0.,.12),(0.,-.12),(-.16,0.),(-.08,.12),(-.08,-.12),(0.,.24),(0.,-.24),(-.24,0.),(-.16,.24),(-.16,-.24),(0.,.36),(0.,-.36)]:
                d=np.array([at_[0],at_[1],0.])
                if plan.WORK[0]-t>WORK:break
                put,w=puts_in(plan.Router(P-d,h.s['base'][2],h.q),h.q,dict(g,p=p),A,p,x,s,d,cap=5,lift=0.);why['%d %.2f %.2f %.2f'%(k,sh['z'],*at_)]=short(w or[])[:3]
                if put is not None:break
            if put is not None:break
        if put is None:note['no_put']=why;raise Stop('no reachable clear place on a shelf')
        off=np.array(at_)
        if np.hypot(*off)<.012:break
    else:raise Stop('base not placed')
    note['put']=dict(p=put['p'].round(3).tolist(),pitch=put['pitch'],inside_mm=[round(1000*a)for a in put['shelf']],why=why);W=put['way']['way']
    for i,(a,A)in enumerate(W):
        last=i==len(W)-1;ok=h.follow(a,A,'lower'if last else'insert'if i==len(W)-2 else'carry',tol=.006 if last else .012,cap=.018 if last else .028,hold=lim)
        if not ok and not last and h.log[-1]['error_mm']>30:raise Stop('carry stalled')
    if h.log[-1]['error_mm']>45:raise Stop('placement stalled')
    release(h,put['exit']-put['p'],r,put['p'])
def release(h,step,r,at_):
    h.grip(0,14,'release');r['stage']='retreat';p,A=h.pose();r['at_last']=see.tow(h.s,np.r_[at_[:2],0.])[:2]
    h.follow(p+[-.03,0,.006],A,'let go',tol=.012,cap=.015);h.follow(p+step,A,'retreat',tol=.02,cap=.03);p,A=h.pose()
    if p[0]>.34:h.follow(np.r_[.30,p[1]*.8,p[2]],A,'retreat more',tol=.03,cap=.035);p,A=h.pose()
    if p[2]>LOW:h.follow(np.r_[.28,p[1]*.7,LOW],A,'below the doors',tol=.03,cap=.035)
LOW=1.24     # hand height that passes under the open doors of a wall cabinet
def slide(h,off,stage,lim=None):
    """Base shift with an open door in front: hand low and close, back first, then sideways, then forward."""
    off=np.asarray(off,float);goal=see.tow(h.s,np.r_[off,0.])[:2];rel=lambda:see.tob(h.s,np.r_[goal,0.])[:2]
    if abs(off[1])>.10:
        p,A=h.pose();h.follow(np.r_[.28,p[1]*.5,min(p[2],LOW)],A,stage+' tuck',tol=.03,cap=.03,hold=lim);h.drive(np.array([min(0.,off[0])-.18,0.]),stage+' back');h.drive(np.array([0.,rel()[1]]),stage+' side')
    return h.drive(rel(),stage)
def place_out(h,S,src,best,world,lim,note,grab,attempt,leg,r):
    """From the enclosure to an ordinary place, with the ordinary release planner."""
    g,R=best['g'],best['R'];p,A=h.pose();h.follow(np.r_[.30,p[1]*.6,p[2]],A,'carry back',tol=.02,cap=.03,hold=lim);p,A=h.pose();h.follow(np.r_[.30,0.,max(1.30,min(p[2],1.42))],A,'carry home',tol=.02,cap=.03,hold=lim);T=see.Scene()
    x=dict(src);x['pts'],p,A=held_points(src,g,R,h);x['support']=p[2]+src['support']-g['p'][2]
    if h.gap()<lim:raise Stop('dropped')
    def dest(T,n):
        for q in T.views:pass
        return pick.destination(T,leg,None,n,None)
    n3=note['put']={};pick.seen(T,h,grab,'carry%d'%attempt,hold=True);T.rebase(h.s);dst=dest(T,n3)
    for k in(0,1):
        if dst is not None:break
        y0=h.yaw();h.turn(y0+(-.6,.6)[k]);pick.seen(T,h,grab,'far%d%d'%(attempt,k),hold=True);h.turn(y0,'turn back');T.rebase(h.s);dst=dest(T,n3)
    if dst is None:raise Stop('destination not seen with the object in hand')
    to=None
    for k in range(3):
        x['pts'],p,A=held_points(src,g,R,h);x['support']=p[2]+src['support']-g['p'][2];P=without(np.concatenate((see.tob(h.s,world),T.points()[0])),x['pts'],p,A);n4=note.setdefault('no_put',{});h.settle();t=plan.WORK[0];to=None
        for off in(pick.wide()if k==0 else[(0.,0.),(0.,.08),(0.,-.08),(-.08,0.),(0.,.16),(0.,-.16),(-.16,0.),(-.08,.16),(-.08,-.16)]):
            d=np.array([off[0],off[1],0.]);e=dst['center']-d[:2]
            if not(.24<e[0]<.88 and np.hypot(*e)<.90 and abs(e[1])<.62):continue
            if plan.WORK[0]-t>WORK//4:break
            put,w=puts_down(plan.Router(P-d,h.s['base'][2],h.q),h.q,g,A,p,x,dst,d)
            if put is not None:to=dict(place=put,off=off);break
            n4['%d %.2f %.2f'%(k,*off)]=short(w or[])[:3]
        if to is None:raise Stop('no reachable clear placement')
        if np.hypot(*to['off'])<.012:break
        slide(h,to['off'],'carry base',lim)
        if h.gap()<lim:raise Stop('dropped')
        pick.seen(T,h,grab,'near%d%d'%(attempt,k),hold=True);T.rebase(h.s);dst=dest(T,n3)
        if dst is None:raise Stop('destination lost')
    put=to['place'];W=put['way']['way']
    for i,(a,A)in enumerate(W):
        last=i==len(W)-1;ok=h.follow(a,A,'lower'if last else'carry',tol=.006 if last else .015,cap=.022 if last else .03,hold=lim)
        if not ok and not last:raise Stop('carry stalled')
    if h.log[-1]['error_mm']>45:raise Stop('placement stalled')
    h.grip(0,14,'release');r['stage']='retreat';p,R1=h.pose();r['at_last']=see.tow(h.s,np.r_[put['p'][:2],0.])[:2];h.follow(p+put['exit']-put['p'],R1,'retreat',tol=.02,cap=.035)
def below(r,q,p,A,p1,R1,w,load):
    """Level way in from the front, under something that hangs over the place."""
    note=[]
    for back in(.17,.21,.13):
        for up in(.004,.02):
            pre=p1+[-back,0,up];pre[0]=max(.24,pre[0])
            bad=r.end(q,pre,R1,w,4)
            if bad:note.append((0,'pre',bad,0.));continue
            q1=arm.solve(q,pre-[0,0,r.z0],R1,n=80)[0];q1,why,f,l=r.leg(q1,pre,R1,p1,R1,w,load,near=True,tolerate=4)      # the last stretch decides, so it is judged first
            if q1 is None:note.append((9,'last',why,round(f,2)));continue
            for W in([(pre,R1),(p1,R1)],[(np.r_[.32,p1[1],p[2]],R1),(pre,R1),(p1,R1)],[(np.r_[.28,p[1],p[2]],A),(np.r_[.28,p1[1],p[2]],R1),(pre,R1),(p1,R1)],[(np.r_[.28,p[1],p[2]],A),(np.r_[.26,p1[1],(p[2]+pre[2])/2],R1),(pre,R1),(p1,R1)]):
                qq,x,R=q,p,A
                for i,(b,Rb)in enumerate(W):
                    qq,why,f,l=r.leg(qq,x,R,b,Rb,w,load,near=i==len(W)-1,tolerate=4,freed=i==0)
                    if qq is None:note.append((i,'way',why,round(f,2)));break
                    x,R=b,Rb
                if qq is not None:return dict(way=W,q=qq,z=float(p[2])),note
    return None,note
def puts_down(r,q,g,A,p,x,dst,d):
    """Ordinary release, first with the hand leaning as it held the thing on the shelf, so the thing lands as it stood, then the general search."""
    low=x['pts'].copy();low[:,2]=x['support'];X=np.vstack((x['pts'],low));L=(X-p)@A;load=payload(X,p,A);w=max(.02,g['width']);why=[];n=0
    held=np.linalg.norm((X-p)[:,:2],axis=1)<.065;held=held if held.sum()>12 else np.ones(len(X),bool)          # what is between and round the fingers comes to the middle of the place, whatever else was taken for the same thing
    for dy in(0.,.6,-.6,1.2,-1.2,1.8,-1.8):
        R1=Rot.from_rotvec([0,0,dy]).as_matrix()@A;Y=L@R1.T;N=Y[held];mid=(N.min(0)+N.max(0))/2;under=-Y[:,2].min()
        for hh in(.012,.03,.06):
            for s in((0.,0.),(.025,0.),(-.025,0.),(0.,.025),(0.,-.025))if dst['r']>.05 else((0.,0.),):
                p1=np.r_[dst['center']-d[:2]-mid[:2]+s,dst['floor']+under+hh]
                if sum(plan.touching(r.P,p1,R1,w,.001,.002))>4:why.append('hand');continue
                bad=r.end(q,p1,R1,w)
                if bad:why.append(bad);continue
                if dst.get('under'):way,m=below(r,q,p,A,p1,R1,w,load);n+=1
                else:way,m=r.go(q,p,A,p1,R1,w,load,lift=0.);n+=1
                if way is None:
                    why.append(('way',m[-1][2:]if m else None))
                    if n>=(12 if dst.get('under')else 6):return None,why
                    continue
                f=R1[:,2]*[1,1,0];f=f/max(1e-6,np.linalg.norm(f))
                for u in((p1-.18*f,p1-.13*f,p1-.18*f-[0,0,.02])if dst.get('under')else())+(p1-.16*f+[0,0,.05],p1-.10*f+[0,0,.12],p1+[-.16,0,.16],p1+[0,0,.24]):
                    if r.leg(way['q'],p1,R1,u,R1,plan.OPEN,tolerate=6,freed=True)[0]is not None:return dict(way=way,p=p1,R=R1,exit=u,drop=hh),None
                why.append('exit')
    return None,why
