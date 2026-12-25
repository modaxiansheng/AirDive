"""Objects into and out of an open enclosure (cabinet, fridge, freezer, oven, microwave): shelves measured in RGB-D,
grasps whose hand can also enter horizontally, straight entry over the front edge, release, straight exit.
Uses the hand, the router and the ordinary placement of pick.py. Inputs are the views, calibration and proprioception only.
Planning is limited by the number of motion checks (plan.WORK), never by a clock."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan,pick,far,look as looks
from pick import Stop,Done
CLOSED={'cabinet','fridge','freezer','microwave','toaster oven','dishwasher'}
G=.01;GX0,GX1,GY0,GY1=.20,1.40,-1.30,1.30;GN=(int(round((GX1-GX0)/G)),int(round((GY1-GY0)/G)))
def cell(p):return((p[:,0]-GX0)/G).astype(int),((p[:,1]-GY0)/G).astype(int)
def grid(p):
    m=np.zeros(GN,bool);i,j=cell(p);k=(i>=0)&(i<GN[0])&(j>=0)&(j<GN[1]);m[i[k],j[k]]=True;return m
def at(i,j):return np.stack((GX0+(np.asarray(i)+.5)*G,GY0+(np.asarray(j)+.5)*G),-1)
# ---------- shelves ----------
def shelves(S,kind,note,low=None):
    """Level surfaces with depth, width, something upright behind them, and free height. Wall cabinets lie well above the counter."""
    P,C,U=S.points();b=see.counter(P,U);k=(U>.95)&(P[:,2]>.35)&(P[:,2]<1.95)&(P[:,0]>.28)&(P[:,0]<1.35)&(abs(P[:,1])<1.25);Q=P[k];out=[]
    h,e=np.histogram(Q[:,2],np.arange(.35,1.96,.004));h=nd.uniform_filter1d(h.astype(float),3)*3;used=np.zeros(len(h),bool)
    for t in np.argsort(-h):
        if h[t]<90:break
        if used[max(0,t-6):t+7].any():continue
        used[t]=True;z=float(np.median(Q[abs(Q[:,2]-e[t]-.002)<.006][:,2]))
        if low is not None:      # a cabinet found by the search, perhaps below a counter
            if abs(z-low)>.05:continue
        elif kind=='cabinet'and b is not None and z<b+.25:continue
        if low is None and b is not None and abs(z-b)<.02:continue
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
            if len(near)<60 or(kind=='cabinet'and low is None and(y1-y0<.24 or(b is not None and z<b+.35))):continue
            twin=next((a for a in out if abs(a['z']-z)<.012 and abs(a['front']-f)<.06 and max(a['y0'],y0)-min(a['y1'],y1)<.30),None)      # one board, cut in two by what stands on it
            if twin:twin.update(front=max(f,twin['front']),back=max(r,twin['back']),wall=max(wall,twin['wall']),y0=min(y0,twin['y0']),y1=max(y1,twin['y1']),area=twin['area']+len(i)*G*G,clear=min([c for c in(ceil,twin['clear'])if c is not None],default=None));continue
            out.append(dict(z=z,front=f,back=r,y0=y0,y1=y1,area=float(len(i)*G*G),clear=ceil,wall=wall,seen=lab==s))
    out.sort(key=lambda a:a['z']);note['shelves']=[[round(a[k],3)if a[k]is not None else None for k in('z','front','back','y0','y1','clear')]for a in out];return out
def move_shelf(s,v0,v1):
    """The same shelf after the base has moved. Rotation is not expected and not supported."""
    d=see.tob(v1,see.tow(v0,np.array([[0.,0.,0.]])))[0];o=dict(s);o.pop('seen',None);o.update(front=s['front']+d[0],back=s['back']+d[0],wall=s['wall']+d[0],y0=s['y0']+d[1],y1=s['y1']+d[1])
    if 'near'in s:o['near']=s['near']+d[:2]
    return o
def contents(S,sh,skip=()):
    """Separate things standing on one shelf, seen from the front."""
    P,C,U=S.points();top=min(.34,(sh['clear']or .36)-.01);k=(P[:,2]>sh['z']+.010)&(P[:,2]<sh['z']+top)&(P[:,0]>sh['front']-.02)&(P[:,0]<sh['back']-.018)&(P[:,1]>sh['y0']+.012)&(P[:,1]<sh['y1']-.012);out=[]
    i=np.nonzero(k)[0]
    if len(i)<10:return out
    m=grid(P[i]);lab,n=nd.label(nd.binary_closing(np.pad(m,3))[3:-3,3:-3]|m,np.ones((3,3)));a,c=cell(P[i]);l=lab[a.clip(0,GN[0]-1),c.clip(0,GN[1]-1)]
    for s in range(1,n+1):
        q=i[l==s]
        if len(q)<20:continue
        p=P[q];w=np.ptp(p,axis=0)
        if sh['clear']is not None and np.quantile(p[:,2],.99)>sh['z']+sh['clear']-.018:continue      # from board to board: a divider or an open door, no thing
        if w[1]>.40 or w[2]<.012 or(w[1]>.7*(sh['y1']-sh['y0'])and w[2]>.12):continue
        g=np.zeros(len(P),bool);g[q]=True;out.append(dict(pts=p,keep=~g,support=sh['z'],area=len(q),shelf=sh,rgb=C[q],lift=.02))
    return out
# ---------- which thing ----------
TALL={'wine':.28,'bottle':.20,'spray':.22,'ketchup':.19,'syrup':.19,'condiment':.18,'oil':.24,'milk':.22,'water':.20,'juice':.20,'soda':.12,'can':.11,'canned':.10,'shaker':.10,'paprika':.14,'pepper':.10,'salt':.10,'jar':.12,'jam':.11,'honey':.13,'mug':.10,'cup':.10,'glass':.12,
      'ladle':.05,'spatula':.03,'knife':.02,'spoon':.02,'whisk':.05,'skewer':.03,'bread':.08,'croissant':.05,'cupcake':.07,'cereal':.26,'box':.18,'coffee':.12,'candle':.10,'bowl':.07}
LONG=set('ladle spatula knife spoon whisk skewer baguette cucumber carrot banana straw'.split())
def height(name):
    x=[TALL[w]for w in looks.words(name)if w in TALL];return x[0]if x else None
def shape(c,name):
    """Distance between the measured size and the usual size of the noun, 0 is typical. General vocabulary, no task list."""
    w=looks.words(name);h=float(np.quantile(c['pts'][:,2],.99)-c['support']);a,b=looks.extent(c['pts']);s=0.;t=height(name)
    lies=False
    if t is not None:
        up=abs(np.log(max(h,.01)/t))/.55;flat=abs(np.log(max(a,.01)/t))/.55+.7+max(0.,(h-.6*a)/.05)      # a bottle may stand or lie
        lies=flat<up and t>=.085;s+=min(2.,flat if lies else up)
    if any(x in LONG for x in w):s+=min(1.5,max(0.,(.16-a)/.05))
    elif a>.17 and a>3.*b:s+=.8            # a stick, but the noun is no long thing
    elif t is not None and t>=.085 and not lies:s+=min(1.5,max(0.,(max(a,b)-.13)/.04))
    return s
KIN=[('croissant','baguette','cupcake','donut','bagel','muffin','bun')]      # everyday look-alikes; the frozen model says yes to all of them
def kin(noun):
    w=looks.words(noun)
    for f in KIN:
        if any(x in f for x in w):return[x for x in f if x not in w][:2]
    return[]
class Few:
    """The frozen model behind a fixed number of questions per episode. The same thing at the same place is asked once."""
    TOTAL=18;ONE=4
    def __init__(self,judge):self.judge=judge;self.used=0;self.memo=[]
    def seek(self,noun,at_):return next((v for n,a,v in self.memo if n==noun and np.linalg.norm(a-at_)<.05),None)
    def __call__(self,*a,**k):self.used+=1;return self.judge(*a,**k)
def alike(c,o):
    """How different two measured things are in sorted size and mean colour, 0 is equal."""
    f=lambda x:np.sort([*looks.extent(x['pts']),float(np.quantile(x['pts'][:,2],.99)-x['support'])]).clip(.012);s=float(abs(np.log(f(c)[1:]/f(o)[1:])).mean())/.5
    a,b=[np.median(np.asarray(x.get('rgb',np.zeros((1,3))),float),0)for x in(c,o)];return min(1.5,s)+min(1.,float(np.linalg.norm(a-b))/120.)
def ask(S,c,noun,judge):
    """Yes minus no of the frozen model for crops of this thing in the views where it is really visible."""
    import names
    s=[];at_=see.tow(S.ref,np.median(c['pts'],0)[None])[0];few=isinstance(judge,Few)
    if few:
        v=judge.seek(noun,at_)
        if v is not None:return v
        if judge.used>=judge.TOTAL:return None
    for w in S.views[::-1]:
        T,K=w['T'],w['K'];p=(see.tow(S.ref,c['pts'])-T[:3,3])@T[:3,:3];p=p[p[:,2]>.05]
        if len(p)<15:continue
        uv=p@K.T;uv=uv[:,:2]/uv[:,2:];h,q=w['depth'].shape;k=((uv>1)&(uv<[q-2,h-2])).all(1)
        if k.mean()<.8:continue
        a=uv[k].round().astype(int);vis=abs(w['depth'][a[:,1],a[:,0]]-p[k,2])<.02
        if vis.mean()<.45:continue
        o=kin(noun)
        if o:v=judge(names.crop(w['rgb'],uv[k][vis],224,3.2,40),[noun,*o],'score');s.append(5.*(float(v[0])-max(map(float,v[1:]))))      # against its look-alikes, with the dish in the picture
        else:s.append(float(judge(names.crop(w['rgb'],uv[k][vis],224,2.,30),[noun],'score')[0]))
        if len(s)>=(1 if few else 2):break
    if few and s:judge.memo.append((noun,at_,float(np.mean(s))))
    return float(np.mean(s))if s else None
def pick_one(S,cands,noun,judge,note,like=None,front=False):
    """Model answer and usual size together. A lone thing is taken unless its size contradicts the noun badly."""
    if not cands:return None
    sz=[shape(c,noun)for c in cands];col=[looks.score(c,noun)if len(c.get('rgb',[]))else None for c in cands];m=[None]*len(cands)
    far=[max(0.,abs(float(np.median(c['pts'][:,1])))-.30)+max(0.,abs(float(np.median(c['pts'][:,1])))-.50)+max(0.,float(np.median(c['pts'][:,0]))-.62)for c in cands]      # the robot stands before its work place
    kin=[0. if like is None else alike(c,like)for c in cands];g=np.array([-1.2*s-2.*f-.8*k+(2.*(c-.5)if c is not None else 0.)for s,c,f,k in zip(sz,col,far,kin)])
    if front and len(cands)>1:      # benchmark knowledge: the thing asked for is set out in the front strip of the counter, other things behind it
        x=np.array([float(np.median(c['pts'][:,0]))for c in cands]);g=g-1.5*np.minimum(1.,(x-x[np.array(sz)<1.9].min()if(np.array(sz)<1.9).any()else x-x.min()).clip(0)/.25)
    if len(cands)>1 and judge is not None:      # the model answers only where measured size, colour and place leave a doubt
        near=[int(i)for i in np.argsort(-g)[:Few.ONE]if g[i]>g.max()-1.3]
        try:
            if len(near)>1:
                for i in near:m[i]=ask(S,cands[i],noun,judge)
        except(RuntimeError,OSError,ValueError)as e:note['judge_error']=repr(e)[:100]
    t=[a+(np.clip(b,-8,8)/2.5 if b is not None else -.5)for a,b in zip(g,m)]
    note.setdefault('which',[]).append(dict(noun=noun,at=[np.median(c['pts'],0).round(3).tolist()for c in cands],top=[round(float(np.quantile(c['pts'][:,2],.99)-c['support']),3)for c in cands],size=np.round(sz,2).tolist(),look=[None if x is None else round(x,2)for x in col],model=[None if x is None else round(x,2)for x in m],total=np.round(t,2).tolist()))
    for c,a,b in zip(cands,t,col):c['total']=float(a);c['hue']=b
    k=int(np.argmax(t));return cands[k]if len(cands)>1 or sz[0]<1.9 else None
def pair(A,B,note):
    """A thing on the counter and its counterpart on the shelf, chosen together: both fit the noun, and they are like each other."""
    if not A or not B:return None,None
    t=np.array([[a.get('total',-9.)+b.get('total',-9.)-1.2*alike(a,b)for b in B]for a in A]);i,j=np.unravel_index(t.argmax(),t.shape);note.setdefault('pairs',[]).append(np.round(t,2).tolist());return A[i],B[j]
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
        if len(p)<25 or(p[:,2]-b<.5*(np.quantile(p[:,2],.98)-b)).mean()<.12:continue      # nothing that floats: the own arm, an open door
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
def slots(P,sh,B,tight=False):
    """Free places for a payload box B=(lo,hi) around the grasp point, best first. Front of the shelf, clear of what stands there."""
    near=sh.get('near');e=.004 if tight else .010;need=(B[0][:2]-e,B[1][:2]+e);H=B[1][2]-B[0][2];k=(P[:,2]>sh['z']+.012)&(P[:,2]<sh['z']+H+.03)&(P[:,0]>sh['front']-.06)&(P[:,0]<sh['back']+.03);O=P[k][:,:2];out=[];w=(B[0]+B[1])/2
    for y in np.arange(sh['y0']+.012,sh['y1']-.012-(B[1][1]-B[0][1]),.02):
        for m in(.012,.004,.025,.05)if tight else(.045,.02,.08,.12,.17,.0):
            c=np.array([sh['front']+m-B[0][0],y-B[0][1]])
            if c[0]+B[1][0]>sh['back']-.004 and m>.0:continue
            if c[0]+B[1][0]>sh['back']+.0:continue
            mid=c+w[:2];cost=1.2*abs(m-.045)+(.8*np.linalg.norm(mid-near)+(9 if np.linalg.norm(mid-near)>(.135 if tight else .125)else 0)if near is not None else .5*abs(mid[1]-.0)+.0)
            if cost<9:out.append((cost,c))
    if not out:return[]
    a,C=np.array([x[0]for x in out]),np.array([x[1]for x in out]);x=O[:,0]-C[:,:1];y=O[:,1]-C[:,1:];k=((x>need[0][0])&(x<need[1][0])&(y>need[0][1])&(y<need[1][1])).sum(1)<=1
    if len(O):g=np.minimum(.25,np.sqrt(((x-w[0])**2+(y-w[1])**2).min(1)));a=a+.4*np.maximum(0.,.12-g)
    out=[(u,c)for u,c,z in zip(a,C,k)if z]
    out.sort(key=lambda a:a[0]);keep=[]
    for a,c in out:
        if all(np.linalg.norm(c-b)>.035 for b in keep):keep.append(c)
        if len(keep)>=8:break
    return keep
def clear_of(p,R,front,load=None):
    """How far the base has to go straight back until hand and payload are in front of the edge."""
    c=[np.array(np.meshgrid(*zip(lo,hi))).reshape(3,-1).T@R.T for lo,hi in arm.hand_parts(plan.OPEN)]
    if load is not None:c.append(np.array(np.meshgrid(*zip(*load[:2]))).reshape(3,-1).T@load[2].T@R.T)
    return float(np.clip(p[0]+np.concatenate(c)[:,0].max()-front+.10,.16,.55))
def backing(r,q,p,R,opening,D,load=None,tolerate=6):
    """Straight way out by the base, the arm keeps its posture. An arm folded back to the chest at shelf height ends at its wrist limit and stays caught."""
    for s in np.arange(.06,D+.03,.06):
        plan.WORK[0]+=1;P=r.P+[s,0.,0.]
        if sum(plan.touching(P,p,R,opening,.002,.003))>tolerate or plan.body(P,q,r.z0)>tolerate:return False
        if load is not None:
            L=(P-p)@R@load[2]
            if((L>load[0]-.002)&(L<load[1]+.002)).all(1).sum()>2:return False
    return True
def puts_in(r,q,g,R,p0,src,sh,d,cap=6,tip=True,lift=.07):
    """Release pose on the shelf plus straight entry and exit, for the payload as held (hand pose p0,R). sh and src are in the frame of S, d is the base shift."""
    low=src['pts'].copy();low[:,2]=src['support']-src.get('hidden',0.);X=np.vstack((src['pts'],low));L=(X-g['p'])@R;load=payload(X,g['p'],R)
    s=dict(sh);D=d[:2];s.update(front=sh['front']-D[0],back=sh['back']-D[0],y0=sh['y0']-D[1],y1=sh['y1']-D[1])
    if 'near'in sh:s['near']=sh['near']-D
    a,b=looks.extent(src['pts']);tall=float(np.ptp(X[:,2]));stand=tall>.8*b and tall>.05;why=[];tried=0;w=max(.02,g['width'])
    goals=[];up_right=np.hypot(*R[:2,2])<.25;W=[(p,dy,az,False)for p in((0.,)if src.get('vessel')or not tip else((0.,.25)if s['clear']is None or tall<s['clear']-.012 else(-.6,-.8,-1.))if stand else(0.,.35,.7,1.))for _,dy,az in turned(R)]
    if up_right and not stand and not src.get('vessel')and tip:      # pads fore and aft: a long thing lies along the shelf and the hand tips over about it
        h0=np.arctan2(R[1,0],R[0,0]);W+=[(p,(az+k-h0+np.pi)%(2*np.pi)-np.pi,az,True)for p in(.42,.6,.8)for az in(0.,.3,-.3)for k in(0.,np.pi)]
    if stand and tip and not src.get('vessel')and s['clear']is not None and tall>=s['clear']-.012 and R[2,2]>-.55:      # too tall to stand: the hand rolls it over, it lies along the shelf
        W+=[(lean,k,az,None)for lean in(.75,.9,.6)for az in(0.,.3,-.3)for k in(1.,-1.)]
    for pitch,dy,az,along in W:
        if True:
            if along is None:
                f=np.array([np.cos(az),np.sin(az),0.]);z=np.sin(pitch)*f+[0,0,-np.cos(pitch)];a=dy*(np.cos(pitch)*f+[0,0,np.sin(pitch)]);R1=np.stack((a,np.cross(z,a),z),1)
            else:R1=Rot.from_rotvec(-pitch*np.array([-np.sin(az),np.cos(az),0.])).as_matrix()@Rot.from_rotvec([0,0,dy]).as_matrix()@R
            if R1[0,2]<.30:continue
            Y=L@R1.T;B=(Y.min(0),Y.max(0))
            free=.10 if s['clear']is None else s['clear']-(B[1][2]-B[0][2])
            if free<.010:why.append('too high');continue
            drop,up=min(.012,.28*free),min(.018,.32*free)
            for n,c in enumerate(slots(r.P,s,B,along is None)):
                more=max(0.,s['z']+.004-hand_low(np.r_[c,s['z']-B[0][2]+drop],R1,s['front']-.01,w if along is False else plan.OPEN))      # let a flat thing fall a little when the fingers need the room
                if more>(0. if(stand and pitch>=0 and along is not None)or src.get('vessel')else .055)or more>free-drop-.006:why.append('hand low');continue
                goals.append((n+(30 if stand and pitch>0 and along is not None else 3)*abs(pitch)+abs(az)*3+60*more-(3 if along and a>.16 else 0),np.r_[c,s['z']-B[0][2]+drop+more],R1,pitch,B,drop+more,min(up,max(.006,free-drop-more-.004))))
    if not goals:return None,why or['no slot']
    lost={};goals.sort(key=lambda a:a[0]);bad=r.ends(q,[(a[1],a[2],w)for a in goals]);why+=[b for b in bad if b]
    for (_,p1,R1,pitch,B,drop,up),b in zip(goals,bad):
        if b or lost.get(R1.tobytes(),0)>=2:continue      # another heading instead of a third neighbour of a blocked one
        r.wide=min(.008,.4*up+.001);way,n=enter(r,q,p0,R,p1,R1,w,load,s['front'],raised=up,lift=lift);r.wide=.008;tried+=1
        if way is None:
            why.append(('way',n[-1][2:]if n else None));lost[R1.tobytes()]=lost.get(R1.tobytes(),0)+1
            if tried>=cap:return None,why
            continue
        for u in(p1-.055*R1[:,2],p1-.055*R1[:,2]*[1.,1.,.3],p1+[-.03,0.,.006]):      # pads leave along the hand axis, then the base goes back
            qu=r.leg(way['q'],p1,R1,u,R1,plan.OPEN,tolerate=6,freed=True)[0]
            if qu is None:continue
            D=clear_of(u,R1,s['front'])
            if backing(r,qu,u,R1,plan.OPEN,D):return dict(way=way,p=p1,R=R1,exit=u,back=D,drop=drop,pitch=pitch,shelf=[float(p1[0]+B[0][0]-s['front']),float(p1[0]+B[1][0]-s['back'])]),None
        why.append('exit')
    return None,why
def short(why):
    from collections import Counter
    return[[str(k),n]for k,n in Counter(map(str,why)).most_common(6)]
WORK=9000
PLACES=[(x,y)for x in(0.,-.08,-.16,-.24)for y in np.arange(-1.32,1.33,.12)]
def nearby(src,off):a=np.median(src['pts'],0)[:2]-off;return .26<a[0]<.90 and np.hypot(*a)<.92
def hand_low(p,R,front=-9.,opening=plan.OPEN):
    """Lowest point of the hand and the flange behind it that lies beyond the front edge. The surface under a thing is hidden from view, so it is tested as a plane."""
    c=[np.array(np.meshgrid(*zip(lo,hi))).reshape(3,-1).T for lo,hi in arm.hand_parts(opening)];a=np.linspace(0,2*np.pi,12,endpoint=False)
    c+=[np.c_[.05*np.cos(a),.05*np.sin(a),np.full(12,z)]for z in(-.13,-.20)];x=np.concatenate(c)@R.T+p;x=x[x[:,0]>front]
    return float(x[:,2].min())if len(x)else 9.
def upright(src):
    """A standing thing as seen from the robot's side: both flanks are in view, the far side never is.
    Its middle lies half a width behind the nearest surface unless the views already show the whole depth. Also the width at each height, for a neck."""
    X=src['pts'];top=float(np.quantile(X[:,2],.985));h=top-src['support']
    def mid(Y):
        y0,y1=np.quantile(Y[:,1],[.02,.98]);W=float(y1-y0);xn,xf=np.quantile(Y[:,0],[.03,.97]);return np.array([(xn+xf)/2 if xf-xn>.85*W else xn+min(W,.10)/2,(y0+y1)/2]),W
    c,W=mid(X);slabs=[]
    for z in np.arange(src['support']+.01,top-.004,.012):
        Y=X[abs(X[:,2]-z)<.008]
        if len(Y)>=10:slabs.append((float(z),*mid(Y)))
    return dict(c=c,W=W,h=h,top=top,slabs=slabs)
def own(src,p,R,palm=.005):
    """Measured points of the thing itself inside the palm, and between the open pads. The palm front lies only 31 mm behind the middle of the pads:
    a hand that goes deeper than that into a thing pushes it away before it closes."""
    L=(src['pts']-p)@R;lo,hi=arm.hand_parts(plan.OPEN)[0]
    return int(((L>lo-palm)&(L<hi+palm)).all(1).sum()),int(((abs(L[:,0])<plan.OPEN/2)&(abs(L[:,1])<.0106)&(L[:,2]>-.0445)&(L[:,2]<.0093)).sum())
def axis_grasps(src,scene,level,note):
    """Pads left and right of the middle axis of a standing thing. The hand goes in only as far as its palm stays outside the thing,
    and the grasp counts only if the finger tips then still reach the axis, where a round thing is widest. A tall thing is held from the side, a low one from above."""
    u=upright(src);note['upright']=[*np.round(u['c'],3).tolist(),round(u['W'],3),round(u['h'],3)]
    if u['h']<.05 or u['h']<.7*u['W']or u['W']<.018:return[]
    sup,top,h=src['support'],u['top'],u['h'];out=[];k=0
    def at(z):return min(u['slabs'],key=lambda s:abs(s[0]-z))[1:]if u['slabs']else(u['c'],u['W'])
    for t in((1.3,1.5,1.05,.8)if level else(1.3,1.5,1.05,0.,.7,.35)if h>=.10 else(0.,.35,.7,1.05,1.3)):
        R=plan.frame(np.pi/2,t);a=R[:,2]
        for j,z in enumerate([top-.024]if t<.2 else[max(sup+f*h,sup+(.040 if t>1.4 else 0.))for f in(.5,.62,.4)]if t>.9 else[top-.03,sup+.6*h]):
            z=float(np.clip(z,sup+.012,top-.010));c,w=at(z)
            if w>.066 or np.linalg.norm(c-u['c'])>.03:continue
            for back in range(11):
                p=np.r_[c,z]-a*.004*back;palm,pads=own(src,p,R,0.)
                if palm<=2:break
            else:
                note.setdefault('axis_why',[]).append([round(t,2),round(z-sup,3),'palm',palm]);continue
            if pads<6 or(t>.5 and .004*back-.0093>max(.008,.175*w)):note.setdefault('axis_why',[]).append([round(t,2),round(z-sup,3),'pads',pads,back]);continue      # nothing between the pads, or the tips end before the axis
            hit=plan.touching(scene,p,R,plan.OPEN,.003,.004,.06);k+=1
            if sum(hit)>2:note.setdefault('axis_why',[]).append([round(t,2),round(z-sup,3),'hit',hit]);continue
            out.append(dict(p=p,R=R,width=float(w),hit=hit,score=12.-.5*k,yaw=float(np.pi/2),tilt=float(t)+.011*j,under=float(p[2]-sup),top=float(top-p[2]),axis=True,back=back))
    return out
def grasp_list(src,P,level,note):
    """Grasps for a thing on the counter (level False) or on a shelf (level True). Forward leaning ones first, because the hand must look into the enclosure."""
    scene=P[src['keep']]
    if src.get('vessel'):Q=rims(src,plan.thin(scene,.006));note['grasps']=len(Q);return Q
    t=(1.05,1.3,.8,1.5,.55)if level else(.8,1.05,.55,1.25,.35,-.35,0.,-.7,-1.)
    if not level and np.quantile(src['pts'][:,2],.98)-src['support']>.20:t=(1.45,1.25,1.05,*t[2:])
    Q=plan.grasps(src['pts'],src['support'],plan.thin(scene,.006),tilts=t,yaws=18 if level else 12,middle=True);Q=[g for g in Q if sum(g['hit'])<=2 and(not level or(abs(g['yaw']-np.pi/2)<.75 and g['tilt']>0))]
    k=len(Q);Q=[g for g in Q if own(src,g['p'],g['R'])[0]<=3];note['palm_in']=k-len(Q)
    A=axis_grasps(src,plan.thin(scene,.006),level,note);note['axis']=len(A)
    if not A and not level and note['upright'][2]>.066 and note['upright'][3]>.05:      # too wide for the hand: an open cup or pot has a wall
        W=rims(src,plan.thin(scene,.006));note['rim']=len(W)
        if W:src['vessel']=True;note['grasps']=len(W);return W
    Q=A+Q
    edge=src['shelf']['front']if level else -9.;k=len(Q);Q=[g for g in Q if hand_low(g['p'],g['R'],edge)>src['support']+.004];note['too_low']=k-len(Q)
    slim=looks.extent(src['pts'])[1]
    if slim>.020:Q=[g for g in Q if g['width']>(.30 if slim>.07 else .55)*slim]or Q      # held by its body, not by an edge
    flat=not level and np.quantile(src['pts'][:,2],.98)-src['support']<.045
    if flat:
        for g in Q:g['score']-=firm(g,src['pts'])
        Q.sort(key=lambda g:-g['score']);note['flat']=True
    if not level and not flat:      # through the middle of what is seen, not at an end
        m=np.quantile(src['pts'][:,:2],[.03,.97],axis=0).mean(0)
        for g in Q:g['score']-=0. if g.get('axis')else 6.*max(0.,float(np.linalg.norm(g['p'][:2]-m))-.012)
        Q.sort(key=lambda g:-g['score'])
    best={}
    for g in Q:best.setdefault((round(g['yaw'],2),round(g['tilt'],2)),g)
    note['grasps']=len(Q)
    if flat:return sorted(best.values(),key=lambda g:-g['score']+.7*abs(g['tilt']))      # an upright hand puts the whole pads on a low thing; it tips over later
    return sorted(best.values(),key=lambda g:-g['score']-.9*min(.9,g['R'][0,2])*(not level))
def firm(g,X):
    """What makes a flat or bent thing turn out of the pads: a gap between them, sloping sides, a hold far from the middle."""
    L=(X-g['p'])@g['R'];L=L[abs(L[:,1])<.012];x=np.sort(L[:,0]);bad=0.
    if len(x)<6:return 1.
    if np.diff(x).max()>.013:bad+=1.2      # two arms of a bend between the pads
    s=[]
    for side in(.95,.05):
        e=[(y,np.quantile(L[abs(L[:,1]-y)<.005][:,0],side))for y in(-.007,0.,.007)if(abs(L[:,1]-y)<.005).sum()>=3]
        if len(e)>1:s.append((e[-1][1]-e[0][1])/(e[-1][0]-e[0][0]))
    if s:bad+=.8*min(1.5,max(abs(v)for v in s))
    return bad+4.*max(0.,float(np.linalg.norm(g['p'][:2]-X[:,:2].mean(0)))-.01)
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
def carried(q,p,R,z0):
    """Joints after lifting and bringing the thing to the chest, followed step by step. None when a joint limit is in the way."""
    for b in(p+[0,0,.10],np.r_[min(p[0],.34),p[1],max(p[2]+.10,1.20)],np.r_[.30,0.,1.32]):
        n=max(1,int(np.ceil(np.linalg.norm(b-p)/.05)))
        for k in range(1,n+1):
            plan.WORK[0]+=1;q,e,w,lim=arm.solve(q,p+(b-p)*k/n-[0,0,z0],R,n=25)
            if e>.012 or w>.10 or lim<.03:return None
        p=b
    return q
def options_in(src,P,shs,q,p0,R0,z0,note,limit=14,rise=0.):
    """A grasp on the counter that also has a place on a shelf, each with its own base place."""
    t=plan.WORK[0];scene=P[src['keep']];Q=grasp_list(src,P,False,note);note['why']=[];tally={}
    def tell(k):tally[k]=tally.get(k,0)+1
    routers={}
    def router(d):
        k=(round(d[0],3),round(d[1],3))
        if k not in routers:routers[k]=plan.Router(scene-d,z0,q)
        return routers[k]
    ups={}
    def router_up(d):
        k=(round(d[0],3),round(d[1],3))
        if k not in ups:ups[k]=plan.Router(scene-d,z0+rise,q)if rise else router(d)
        return ups[k]
    hold={};fail=[];tall=all(s['clear']is not None and np.quantile(src['pts'][:,2],.98)-src['support']>s['clear']-.012 for s in shs)
    for off in pick.offsets(None):
        if not nearby(src,np.array(off)):continue
        d=np.array([off[0],off[1],0.]);r=router(d);n=0
        for gi,g in enumerate(Q):
            if plan.WORK[0]-t>WORK:note['work']=1;note['tally']=tally;note['no_place']=short(fail);return None
            if len(hold)>=(40 if tall else 90)and not any(hold.values()):note['tally']=tally;note['no_place']=short(fail);note['hopeless']=tall;return None      # a fixed number of grasps without any place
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
                            put,why=puts_in(router_up(e),arm.START,g,R,np.r_[.30,0.,max(1.32,sh['z']-.05)+rise],src,sh,e,cap=2,lift=0.)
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
                qc=carried(way['q'],g['p']-d,R,z0)
                if qc is None:tell('carry limit');continue
                note['tally']=tally;h=hold[key];note['to']=dict(shelf=round(h['sh']['z'],3),off=h['off'],pitch=h['put']['pitch'],at=h['put']['p'].round(3).tolist());return dict(g=g,R=R,way=way,off=off,place=None,to=h)
            if n>=limit:break
    note['tally']=tally;note['no_place']=short(fail);return None
def options_out(src,P,q,p0,R0,z0,note):
    """A grasp on a shelf reached over the front edge, with a straight way out for the payload."""
    t=plan.WORK[0];scene=P[src['keep']];sh=src['shelf'];tally={};note['why']=[]
    def tell(k):tally[k]=tally.get(k,0)+1
    for deep in(1,0):
        Q=grasp_list(src,P,True,note)
        for off in[a for a in pick.offsets(None)if abs(a[1])<=.60 and nearby(src,np.array(a))]:
            d=np.array([off[0],off[1],0.]);r=plan.Router(scene-d,z0,q)
            for g in Q:
                if plan.WORK[0]-t>WORK//2:note['tally']=tally;note['work']=1;return None
                for R in(g['R'],g['R']@np.diag([-1.,-1.,1.])):
                    p=g['p']-d
                    if sum(plan.touching(r.P,p,R,plan.OPEN,.001,.002))>4:tell('hand');continue
                    bad=r.end(q,p,R,plan.OPEN)
                    if bad:tell(bad);continue
                    way,why=enter(r,q,p0,R0,p,R,plan.OPEN,None,sh['front']-d[0])
                    if way is None:tell('in');note['last_in']=why[:4];continue
                    w=max(.02,g['width']);low=src['pts'].copy();low[:,2]=src['support'];load=payload(np.vstack((src['pts'],low)),g['p'],R);c=(np.vstack((src['pts'],low))-g['p'])[:,0].max();out=[]
                    for up in(.025,.012,.045):
                        a=p+[0,0,up];qa,why1,_,_=r.leg(way['q'],p,R,a,R,w,None,freed=True)
                        if qa is None:tell('up '+why1);continue
                        D=clear_of(a,R,sh['front']-d[0],load)
                        if not backing(r,qa,a,R,w,D,load):tell('out');continue
                        out=[(a,R)];break
                    if not out:continue
                    note['tally']=tally;return dict(g=g,R=R,way=way,off=off,place=None,out=out,back=D)
    note['tally']=tally;return None
# ---------- one transfer ----------
def find(S,leg,note,judge,placed=False):
    """(source, shelves to try). The enclosure may be on either side of the transfer."""
    kind=leg['destination'].split()[-1]if leg['destination'].startswith('beside in')else leg['destination'];src=None;shs=[]
    if leg['source']in CLOSED:
        c=[x for s in shelves(S,leg['source'],note,leg.get('low'))for x in contents(S,s)if see_near(x)];note['inside']=[[*np.median(x['pts'],0).round(3).tolist(),x['area']]for x in c];src=pick_one(S,c,leg['item'],judge,note)
    elif not placed and is_vessel(leg['item']):src=pick_vessel(S,on_counter(S,note,leg),leg,judge,note)
    elif not placed:
        loose=on_counter(S,note,leg);src=pick_one(S,loose,leg['item'],judge,note,front=True);w=leg.get('_want')
        if w is not None and src is not None:      # the thing chosen before: near its last place, and not suddenly of another colour
            old=see.tob(S.ref,np.r_[w['at'],0.])[:2];g=[c['total']+(1. if np.linalg.norm(np.median(c['pts'],0)[:2]-old)<.12 else 0.)-(3. if w['hue']is not None and w['hue']>.5 and(c['hue']or 0.)<.3 else 0.)-(.8*alike(c,leg['_like'])if leg.get('_like')is not None else 0.)for c in loose];k=int(np.argmax(g));src=loose[k]if g[k]>-2.4 else None
    if kind in CLOSED:
        shs=[s for s in shelves(S,kind,note)if s['z']<1.80 and s['z']>.55]
        if leg.get('rank')is not None and shs:shs=shs[leg['rank']:][:1]if len(shs)>=2 else[]      # counted among the levels that are seen
        if leg['destination'].startswith('beside in')and shs:
            c=[x for s in shs for x in contents(S,s)if all(np.linalg.norm(np.median(x['pts'],0)[:2]-see.tob(S.ref,np.r_[a,0.])[:2])>.05 for a,_ in leg.get('_done_in',[]))];x=pick_one(S,c,leg['item'],judge,note)
            if x is None:
                note['mate']='guess'if c else'none'
                if not c:shs.sort(key=lambda s:abs(s['z']-1.35)+.3*abs((s['y0']+s['y1'])/2)-.5*min(.3,s['y1']-s['y0']));return src,shs
                x=max(c,key=lambda b:b.get('total',-9.))
            if not placed and src is not None and leg.get('_want')is None:src,x=pair(loose,c,note)
            elif leg.get('_like')is not None:x=max(c,key=lambda b:b['total']-1.2*alike(b,leg['_like'])-(0. if leg.get('_mate')is None or np.linalg.norm(np.median(b['pts'],0)[:2]-see.tob(S.ref,np.r_[leg['_mate'],0.])[:2])<.06 else 2.))
            s=dict(x['shelf']);p=np.median(x['pts'],0)[:2];leg['_mate']=see.tow(S.ref,np.r_[p,0.])[:2];s['near']=np.array([p[0]+.015,p[1]]);note['near']=s['near'].round(3).tolist();shs=[s]
        shs.sort(key=lambda s:abs(s['z']-1.35)+.3*abs((s['y0']+s['y1'])/2)-.5*min(.3,s['y1']-s['y0']))
    return src,shs
def see_near(x):p=np.median(x['pts'],0);return p[0]<1.15 and abs(p[1])<.95
def transfer(leg,h,v,grab,judge=None):
    """leg: item, source, destination. h: the episode's hand. At least one side is an enclosure."""
    r=dict(leg=leg,log=h.log,tries=[],stage='parse');begin=h.n;to_shelf=leg['destination'].split()[-1]in CLOSED;fromin=leg['source']in CLOSED;looked=0;h.current=r
    def more(S,note):
        nonlocal looked
        low(h)
        while looked<4:
            looked+=1
            if fromin and leg.get('low')is None and looked>2:break      # nothing near: look for another cabinet
            if pick.survey(S,h,grab,looked-1,note,leg):return True
        if fromin and far.search(h,grab,leg,judge,note.setdefault('far',{})):
            looked=2;S.views.clear();pick.seen(S,h,grab,'there%d'%len(leg['_far']));return True
        return False
    try:
        S=see.Scene();S.add(v,h.q,'left');pick.seen(S,h,grab,'start',('right',));grabs=0
        for attempt in range(8):
            note={};r['tries'].append(note);S.rebase(h.s);src,shs=find(S,leg,note,judge)
            if src is None or(to_shelf and not shs):
                if not more(S,note):raise Stop('no unique source'if src is None else'no shelf')
                continue
            if grabs>=3:raise Stop('attempts used')
            if not fromin and not src.get('vessel'):leg['_want']=dict(at=see.tow(S.ref,np.r_[np.median(src['pts'],0)[:2],0.])[:2],hue=src.get('hue'));leg['_like']=src
            h.settle();h.close=0.;P=S.points()[0]
            if fromin:note['torso']=bool(high(h,P,None,note))
            p,R=h.pose();z0=h.s['base'][2];d=aside(h,P)if fromin and not note['torso']else None
            if d is not None:note['torso_aside']=d;best=dict(off=d)      # first to a place where the torso can rise, then the grasp is planned there
            else:best=options_out(src,P,h.q,p,R,z0,note)if fromin else options_in(src,P,shs,h.q,p,R,z0,note,rise=h.z_top-z0)
            if best is None:
                if note.get('hopeless'):raise Stop('taller than the shelf space')
                if not more(S,note):raise Stop('no reachable clear route')
                continue
            for k in range(3):
                if np.hypot(*best['off'])<.012:break
                if k==2:raise Stop('base shift not sufficient')
                note.setdefault('drove',[]).append(list(best['off']));slide(h,best['off'],'base');pick.seen(S,h,grab,'moved%d%d'%(attempt,k));S.rebase(h.s);n2=note['after%d'%k]={};src,shs=find(S,leg,n2,judge)
                if src is None or(to_shelf and not shs):raise Stop('lost after base shift')
                P=S.points()[0]
                if fromin:high(h,P,None,n2)
                p,R=h.pose();z0=h.s['base'][2];best=options_out(src,P,h.q,p,R,z0,n2)if fromin else options_in(src,P,shs,h.q,p,R,z0,n2,rise=h.z_top-z0)
                if best is None:raise Stop('no route after base shift')
            g=best['g'];note.update(grasp=dict(p=g['p'].round(3).tolist(),width=round(g['width'],3),yaw=round(g['yaw'],2),tilt=g['tilt'],off=list(best['off'])));r['stage']='pick';grabs+=1;ok=True;W=best['way']['way']
            for i,(a,A)in enumerate(W):
                last=i==len(W)-1;ok=h.follow(a,A,'descend'if last else'approach',tol=.005 if last else .015,cap=.016 if last else .035)
                if not ok and not last:raise Stop('approach stalled')
            if not ok and h.log[-1]['error_mm']>20:
                for a,A in W[-2::-1][:2]:h.follow(a,A,'back out',tol=.02)
                S=pick.refresh(h,grab,'retry%d'%attempt);continue
            spot=(h.s['base'][:2].copy(),*h.pose());grab('dbg_pre%d'%attempt,'wrist');h.grip(1,18,'close');held=h.gap();grab('dbg_post%d'%attempt,'wrist');note['held_mm']=round(1000*held,1);good=held<.0775 and held>(.0012 if src.get('vessel')else max(.004,.35*g['width']));lim=max(.001 if src.get('vessel')else .0035,.5*held);lift=best['out']if fromin else[(g['p']+[0,0,.10],best['R'])]
            if good:
                try:
                    for a,A in lift:h.follow(a,A,'lift',tol=.015,cap=.025,hold=lim)
                    good=h.gap()>lim
                    if good and fromin:h.drive(np.array([-best['back'],0.]),'out base');good=h.gap()>lim
                except Stop as e:
                    if str(e)!='slipped':raise
                    good=False
            if good and not fromin:
                S2=see.Scene();pick.seen(S2,h,grab,'lift%d'%attempt,hold=True);Q=S2.points()[0];m0=np.median(src['pts'],0);left=(np.linalg.norm(Q[:,:2]-m0[:2],axis=1)<.02)&(abs(Q[:,2]-src['pts'][:,2].max())<.008);note['remaining']=int(left.sum());good=left.sum()<6
            if not good:
                note['failed']='not held';h.grip(0,12,'reopen');p,R=h.pose()
                if fromin:
                    b=see.tob(h.s,np.r_[spot[0],0.])[0];leave(h,max(.02,best['back']+b));h.drive(see.tob(h.s,np.r_[spot[0],0.])[:2],'again base')
                else:h.follow(np.r_[p[:2],max(p[2],best['way']['z'])],R,'rise',tol=.02);h.follow(pick.HOME,h.R0,'look again',tol=.04,rot=.15)      # out of its own picture
                S=pick.refresh(h,grab,'retry%d'%attempt);continue
            r['stage']='place';lim=max(.0009 if src.get('vessel')else .0035,.45*held)
            # Static scene: everything measured before, without the thing now in the hand.
            world=[see.tow(S.ref,P[src['keep']])]
            try:
                if to_shelf:place_in(h,S,src,shs,best,world[0],lim,note,grab,attempt,leg,r)
                else:place_out(h,S,src,best,world[0],lim,note,grab,attempt,leg,r,spot)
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
    low(h,lim);b,p,A=spot;q,_=h.pose();h.follow(np.r_[.30,q[1]*.5,max(1.24,min(q[2],1.32))],A,'give back',tol=.03,hold=lim);slide(h,see.tob(h.s,np.r_[b,0.])[:2],'give back base',lim)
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
        note['torso']=bool(high(h,np.concatenate((see.tob(h.s,world),T.points()[0]))if T.views else see.tob(h.s,world),lim,note))
        if not note['torso']and k<2:      # under an open door or the cabinet: the base steps to where the arm can rise
            d=aside(h,see.tob(h.s,world));note.setdefault('torso_aside',[]).append(d)
            if d is not None:
                slide(h,np.array(d),'carry base off',lim)
                if h.gap()<lim:raise Stop('dropped')
                note['torso']=bool(high(h,see.tob(h.s,world),lim,note))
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
    note['put']=dict(p=put['p'].round(3).tolist(),pitch=put['pitch'],inside_mm=[round(1000*a)for a in put['shelf']],why=why);W=put['way']['way'];h.turns=[A for _,A in W[::-1]]+[h.pose()[1]]+[A for _,A in best['way']['way'][::-1]]
    for i,(a,A)in enumerate(W):
        last=i==len(W)-1;ok=h.follow(a,A,'lower'if last else'insert'if i==len(W)-2 else'carry',tol=.006 if last else .012,cap=.018 if last else .022,hold=lim)
        if not ok and not last and h.log[-1]['error_mm']>30:raise Stop('carry stalled')
    if h.log[-1]['error_mm']>45:raise Stop('placement stalled')
    release(h,put['exit']-put['p'],r,put['p'],put['back'])
def release(h,step,r,at_,back):
    h.grip(0,14,'release');r['stage']='retreat';p,A=h.pose();r['at_last']=see.tow(h.s,np.r_[at_[:2],0.])[:2]
    h.follow(p+step,A,'let go',tol=.012,cap=.018);leave(h,back)
def unwind(h,p,stage,lim=None,tol=.03):
    """To p with the hand turned back over the same orientations it came by. The short way round can end at a wrist limit."""
    W=list(getattr(h,'turns',[]));h.turns=[];a,A=h.pose();W=[R for R in W if Rot.from_matrix(R@A.T).magnitude()>.15];n=len(W)
    for k,R in enumerate(W):h.follow(a+(np.asarray(p)-a)*(k+1)/(n+1),R,stage,tol=.04,rot=.2,cap=.03,hold=lim)
    return h.follow(p,h.R0,stage,tol=tol,rot=.15,cap=.035,hold=lim)
def leave(h,back,lim=None,stage='leave'):
    """Out of the enclosure with the base, the arm as it is. Then the hand goes down in front of it, where the arm has room."""
    h.drive(np.array([-back,0.]),stage+' base');p,A=h.pose()
    if lim is not None and h.gap()<lim:raise Stop('dropped')
    if h.up():
        if lim is None:unwind(h,np.r_[np.clip(p[0]-.05,.36,.44),p[1]*.6,p[2]],stage+' in',tol=.04)
        low(h,lim);return
    if lim is not None:
        if p[2]>LOW:h.follow(np.r_[np.clip(p[0]-.05,.38,.46),p[1]*.7,LOW],A,stage+' down',tol=.03,rot=.15,cap=.035,hold=lim)
    else:unwind(h,np.r_[np.clip(p[0]-.05,.38,.46),p[1]*.7,min(p[2],LOW)],stage+' down')
def untangle(h):
    """A caught arm: the base goes back, the hand comes down stretched forward in the reset orientation."""
    h.drive(np.array([-.25,0.]),'untangle base')
    if h.up():h.rise(h.z_low,'torso down')
    p,_=h.pose()
    for x,z in((.52,min(p[2],1.16)),(.42,1.22)):unwind(h,np.r_[x,p[1]*.4,z],'untangle')
LOW=1.24     # hand height that passes under the open doors of a wall cabinet
def high(h,P=None,hold=None,note=None):
    """Torso up for work at a wall cabinet: the shelf then lies about as low before the arm as the counter does at the start.
    Not done when the measured scene has something over the arm or the hand on the way up."""
    if h.s['base'][2]>h.z_top-.03:return True
    z0=float(h.s['base'][2])
    if P is not None:
        r=plan.Router(P,z0,h.q);p,R=h.pose()
        for dz in np.arange(.04,h.z_top-z0+.03,.04):
            if plan.body(r.P,h.q,z0+dz)>4 or(hold is None and sum(plan.touching(r.P-[0,0,dz],p,R,plan.OPEN,.004,.006))>4):
                if note is not None:note['torso_blocked']=round(float(dz),2)
                return False
    return h.rise(h.z_top,'torso up',hold)
def room(h,P,d=(0.,0.)):
    """Can the arm as it is go up with the torso, the base moved by d? Open doors and the cabinet floor hang over the arm."""
    z0=float(h.s['base'][2]);Q=P-[d[0],d[1],0.];Q=Q[(np.linalg.norm(Q[:,:2],axis=1)<1.1)&(Q[:,2]>z0+.2)]
    return all(plan.body(Q,h.q,z0+dz)<=4 for dz in np.arange(.04,h.z_top-z0+.03,.04))
def aside(h,P):
    """The nearest base place from which the torso can rise, or None."""
    return next((d for d in((0.,-.14),(0.,.14),(-.10,0.),(-.10,-.14),(-.10,.14),(0.,-.26),(0.,.26),(-.20,0.),(-.20,-.20),(-.20,.20))if room(h,P,d)),None)
def low(h,hold=None):
    """Torso down again. The hand comes down with it, so it is first brought before the chest."""
    if not h.up():return True
    p,A=h.pose()
    if p[0]>.47 or abs(p[1])>.30:h.follow(np.r_[min(p[0],.42),p[1]*.6,p[2]],A,'torso clear',tol=.04,rot=.2,cap=.03,hold=hold)
    return h.rise(h.z_low,'torso down',hold)
def slide(h,off,stage,lim=None):
    """Base shift with an open door in front: hand low and close, back first, then sideways, then forward."""
    off=np.asarray(off,float);goal=see.tow(h.s,np.r_[off,0.])[:2];rel=lambda:see.tob(h.s,np.r_[goal,0.])[:2]
    if abs(off[1])>.10:
        low(h,lim);p,A=h.pose();h.follow(np.r_[.28,p[1]*.5,min(p[2],LOW)],A,stage+' tuck',tol=.03,cap=.03,hold=lim);h.drive(np.array([min(0.,off[0])-.18,0.]),stage+' back');h.drive(np.array([0.,rel()[1]]),stage+' side')
    return h.drive(rel(),stage)
def place_out(h,S,src,best,world,lim,note,grab,attempt,leg,r,spot):
    """From the enclosure to an ordinary place, with the ordinary release planner."""
    g,R=best['g'],best['R'];p,A=h.pose()
    if h.up():h.follow(np.r_[np.clip(p[0],.36,.44),p[1]*.6,p[2]],A,'carry back',tol=.03,cap=.03,hold=lim);low(h,lim);p,A=h.pose()
    h.follow(np.r_[np.clip(p[0],.42,.50),p[1]*.6,min(p[2],1.30)],A,'carry down',tol=.02,cap=.03,hold=lim);p,A=h.pose();h.follow(np.r_[.30,0.,max(1.30,min(p[2],1.42))],A,'carry home',tol=.02,cap=.03,hold=lim);far.homeward(h,lim)if getattr(h,'trail',None)else h.drive(see.tob(h.s,np.r_[spot[0],0.])[:2],'carry forward');T=see.Scene()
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
            if plan.WORK[0]-t>WORK//2:break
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
        last=i==len(W)-1;ok=h.follow(a,A,'lower'if last else'carry',tol=.006 if last else .015,cap=.02 if last else .024,hold=lim)
        if not ok and not last:raise Stop('carry stalled')
    if h.log[-1]['error_mm']>45:raise Stop('placement stalled')
    h.grip(0,14,'release');r['stage']='retreat';p,R1=h.pose();r['at_last']=see.tow(h.s,np.r_[put['p'][:2],0.])[:2];h.follow(p+put['exit']-put['p'],R1,'retreat',tol=.02,cap=.035)
def puts_down(r,q,g,A,p,x,dst,d):
    """Ordinary release, first with the hand leaning as it held the thing on the shelf, so the thing lands as it stood, then the general search."""
    low=x['pts'].copy();low[:,2]=x['support'];X=np.vstack((x['pts'],low));L=(X-p)@A;load=payload(X,p,A);w=max(.02,g['width']);why=[];n=0
    for dy in(0.,.6,-.6,1.2,-1.2,1.8,-1.8):
        R1=Rot.from_rotvec([0,0,dy]).as_matrix()@A;Y=L@R1.T;mid=(Y.min(0)+Y.max(0))/2;under=-Y[:,2].min()
        for hh in(.012,.03,.06):
            for s in((0.,0.),(.04,0.),(-.04,0.),(0.,.04),(0.,-.04))if dst['r']>.05 else((0.,0.),):
                p1=np.r_[dst['center']-d[:2]-mid[:2]+s,dst['floor']+under+hh]
                if sum(plan.touching(r.P,p1,R1,w,.001,.002))>4:why.append('hand');continue
                bad=r.end(q,p1,R1,w)
                if bad:why.append(bad);continue
                way,m=r.go(q,p,A,p1,R1,w,load,lift=0.);n+=1
                if way is None:
                    why.append(('way',m[-1][2:]if m else None))
                    if n>=6:return None,why
                    continue
                f=R1[:,2]*[1,1,0];f=f/max(1e-6,np.linalg.norm(f))
                for u in(p1-.16*f+[0,0,.05],p1-.10*f+[0,0,.12],p1+[-.16,0,.16],p1+[0,0,.24]):
                    if r.leg(way['q'],p1,R1,u,R1,plan.OPEN,tolerate=6,freed=True)[0]is not None:return dict(way=way,p=p1,R=R1,exit=u,drop=hh),None
                why.append('exit')
    return None,why
