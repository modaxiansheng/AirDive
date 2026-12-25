"""Press the switch lever of an electric kettle. Robot's own left, right and wrist RGB-D only.
A kettle is a round tall body with a handle on one side; the lever is the small ledge low on that same side.
The hand comes in level or from above with closed fingers, on the side with the most measured clearance, and presses down."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan
from hand import Hand,Stop,Done,NoView,look
def circle(q,lo=.045,hi=.13,tol=.004,seed=0):
    """Circle with the longest supported arc through planar points."""
    g=np.random.default_rng(seed);best=(0,None)
    if len(q)<12:return None
    for _ in range(250):
        x=q[g.choice(len(q),3,replace=False)];A=np.c_[2*x,np.ones(3)]
        if abs(np.linalg.det(A))<1e-7:continue
        w=np.linalg.solve(A,(x**2).sum(1));r=np.sqrt(max(0,w[2]+w[0]**2+w[1]**2))
        if not lo<r<hi:continue
        k=abs(np.linalg.norm(q-w[:2],axis=1)-r)<tol;a=((np.arctan2(*(q[k]-w[:2]).T)+np.pi)/(2*np.pi)*36).astype(int);s=len(np.unique(a))+.2*k.mean()
        if s>best[0]:best=(s,k)
    if best[1]is None:return None
    k=best[1]
    for _ in range(3):
        x=q[k];w=np.linalg.lstsq(np.c_[2*x,np.ones(len(x))],(x**2).sum(1),rcond=None)[0];r=float(np.sqrt(max(0,w[2]+w[0]**2+w[1]**2)));k=abs(np.linalg.norm(q-w[:2],axis=1)-r)<tol
        if k.sum()<8:return None
    return w[:2],r,best[0]/36
def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi
def locate(P,b,near,note):
    """Body axis and radius, handle bearing, lever contact. Everything is measured; None when the shape is not there."""
    k=(P[:,2]>b+.012)&(P[:,2]<b+.34)&(P[:,0]>.18)&(P[:,0]<.85)&(abs(P[:,1])<.60);X=P[k]
    tall=X[X[:,2]>b+.12];out=[]
    if len(tall)<30:note['why']='nothing tall';return None
    # Seeds: columns of tall points on a coarse grid, nearest to the hand first.
    c=np.unique(np.round(tall[:,:2]/.08).astype(int),axis=0)*.08;c=c[np.argsort(np.linalg.norm(c-near,axis=1))][:8]
    for s in c:
        Y=X[np.linalg.norm(X[:,:2]-s,axis=1)<.17]
        rim=float(np.quantile(Y[:,2],.98)-b)if len(Y)>30 else .2      # the lid is seen from above, so its outline is the most complete circle
        for lo,hi in((.012,.045),(.045,.09),(.012,.09),(rim-.016,rim+.012)):
            q=Y[(Y[:,2]>b+lo)&(Y[:,2]<b+hi)][:,:2];f=circle(q)
            if f is None or f[2]<.30:continue
            w,r,arc=f
            D=X[:,:2]-w;d=np.linalg.norm(D,axis=1);a=np.arctan2(D[:,1],D[:,0]);h=X[:,2]-b
            body=(d<r+.006)&(h>.08);top=float(np.quantile(h[body],.98))if body.sum()>20 else 0.
            if not .12<top<.34:continue
            H=(d>r+(.030 if lo>.1 else .012))&(d<r+.110)&(h>.085)&(h<top+.02);L=(d>r+.006)&(d<r+.060)&(h>.020)&(h<.085)
            o=dict(axis=w,r=r,arc=arc,top=top,handle_n=int(H.sum()),lever=None)
            z=a[H]if H.sum()>=8 else None
            if z is not None:
                # Bearing with the most handle points inside a 40 degree sector.
                g=np.linspace(-np.pi,np.pi,72,endpoint=False);n=[(abs(wrap(z-t))<.35).sum()for t in g];t=g[int(np.argmax(n))];t=t+np.median(wrap(z[abs(wrap(z-t))<.35]-t));o['handle']=float(t);o['handle_share']=float(max(n)/len(z))
                L&=abs(wrap(a-t))<.45
            if L.sum()>=5:
                Q=X[L];g=np.linspace(-np.pi,np.pi,72,endpoint=False);n=[(abs(wrap(a[L]-t))<.20).sum()for t in g];t=g[int(np.argmax(n))];Q=Q[abs(wrap(a[L]-t))<.25]
                # The ledge is the height with the most points seen from above.
                hist,e=np.histogram(Q[:,2]-b,np.arange(.016,.092,.004));hist=hist[:-1]+hist[1:];m=e[hist.argmax()]+.004;q=Q[abs(Q[:,2]-b-m)<.007]
                rr=np.linalg.norm(q[:,:2]-w,axis=1)
                if len(q)>=5 and np.quantile(rr,.95)-r>.012:
                    v=np.median(q[:,:2]-w,0);t=float(np.arctan2(v[1],v[0]));o['lever']=dict(n=len(q),bearing=t,reach=float(np.quantile(rr,.95)-r),top=float(np.quantile(q[:,2],.7)-b))
            score=arc+2.*r+.4*(o['handle_n']>=8)+.6*(o['lever']is not None)-.8*np.linalg.norm(w-near);out.append(dict(o,score=float(score)))
    note['bodies']=[{k:(np.round(v,3).tolist()if isinstance(v,(np.ndarray,float))else v)for k,v in o.items()}for o in sorted(out,key=lambda o:-o['score'])[:3]]
    out=[o for o in out if o['lever']or(o.get('handle_share',0)>.6)]
    for o in out:o['score']+=free(X,o['axis'],b,o['top'],note)
    if not out:note['why']='no body with a handle or a ledge';return None
    o=max(out,key=lambda o:o['score']);l=o['lever'];t=l['bearing']if l else o['handle']
    if l and 'handle'in o:t=t+.35*wrap(o['handle']-t)*(abs(wrap(o['handle']-t))<.3)
    r=o['r']+(max(.014,min(.62*l['reach'],.030))if l else .022);z=b+(l['top']if l else .060)
    o.update(bearing=float(t),contact=np.r_[o['axis']+r*np.array([np.cos(t),np.sin(t)]),z]);note['chosen']={k:(np.round(v,4).tolist()if isinstance(v,(np.ndarray,float))else v)for k,v in o.items()if k!='lever'};note['ledge']=l
    return o
def free(X,w,b,top,note):
    """A kettle stands alone: apart from its handle nothing tall touches it, and its outline is alike at every height.
    Returns 0 for a slim free body, down to -2 for a corner or a side of a larger machine."""
    d=np.linalg.norm(X[:,:2]-w,axis=1);h=X[:,2]-b;k=h>.10;Q=X[k&(d<.30)][:,:2]
    if len(Q)<20:return -1.
    # Grow from the points near the axis over 15 mm cells. The size of what hangs together is the size of the thing.
    c=np.floor((Q-w)/.012).astype(int)+32;G=np.zeros((64,64),bool);ok=((c>=0)&(c<64)).all(1);G[tuple(c[ok].T)]=True
    from scipy import ndimage as nd
    lab,n=nd.label(nd.binary_dilation(G,iterations=1));i,j=np.indices(G.shape);near=lab[(np.hypot(i-32,j-32)<9)&(lab>0)]
    if not len(near):return -1.
    m=(lab==np.bincount(near).argmax())&G;q=np.argwhere(m)*.012;q=q-q.mean(0);e=np.linalg.eigh(q.T@q)[1];s=np.ptp(q@e,axis=0);a,wide=sorted(s)
    note.setdefault('sizes',[]).append([np.round(w,3).tolist(),round(float(wide),3),round(float(a),3)])
    return -float(np.clip((wide-.27)/.05,0,1)+np.clip((a-.20)/.04,0,1)+np.clip((top-.29)/.03,0,1))
def solid(P,o,b):
    """Scene without the ledge, plus the unseen half of the kettle: its mirror image across the handle plane and its round body."""
    w,t=o['axis'],o['bearing'];D=P[:,:2]-w;d=np.linalg.norm(D,axis=1);h=P[:,2]-b;c=o['contact']
    e=np.array([np.cos(t),np.sin(t)]);n=np.array([-e[1],e[0]]);u,v=D@e,D@n
    ledge=(h>.008)&(h<c[2]-b+.012)&(u>o['r']+.004)&(u<o['r']+.07)&(abs(v)<.022)
    near=(d<o['r']+.10)&(h>.006)&(h<.36)&~ledge;M=P[near].copy();M[:,:2]-=2*v[near][:,None]*n
    a,zz=np.meshgrid(np.linspace(0,2*np.pi,48,endpoint=False),np.arange(.01,.10,.01));ring=np.c_[w[0]+.98*o['r']*np.cos(a.ravel()),w[1]+.98*o['r']*np.sin(a.ravel()),b+zz.ravel()]
    return np.vstack((P[~ledge],M,ring))
def room(P,p,R,opening=0.):
    """Smallest gap between the hand boxes and the points, clipped at 50 mm."""
    L=(P-p)@R;g=.05
    for lo,hi in arm.hand_parts(opening):
        x=np.maximum(np.maximum(lo-L,L-hi),0);g=min(g,float(np.sqrt((x*x).sum(1)).min()))
    return g
OPEN=.078;ONE=OPEN/2+.0135      # one finger's centre is this far from the grip site when the hand is open
def poses(P,o,b,note,least=.0035):
    """Hand poses with a closed finger tip over the ledge. Bearings all around the outer half and several pitches.
    The tip may stay near the outer end of the ledge: an 8 mm overlap is enough and keeps the palm away from the handle.
    A second family opens the hand and presses with one finger only. The palm then stands beside a low handle, not under it."""
    c=o['contact'];near=P[np.linalg.norm(P-c,axis=1)<.30];up=near[near[:,2]>b+.004];out=[];best={}
    l=o['lever'];e=np.array([np.cos(o['bearing']),np.sin(o['bearing'])]);n=np.array([-e[1],e[0]]);reach=l['reach']if l else .045
    u,v=np.meshgrid(np.arange(o['r']+.35*reach,o['r']+reach,.003),np.arange(-.008,.0081,.004));slab=o['axis']+u.reshape(-1,1)*e+v.reshape(-1,1)*n
    for da,(wide,off)in[(d,w)for w in((0.,0.),(OPEN,ONE),(OPEN,-ONE))for d in np.deg2rad(np.arange(-75,76,15)if w[0]==0 else np.r_[np.arange(-105,-29,15),np.arange(30,106,15)])]:
        f=o['bearing']+np.pi+da;a=np.array([np.cos(f),np.sin(f)]);s=np.array([-a[1],a[0]])
        for pitch in np.deg2rad([0,5,13,22,34,46,60]):
            z=np.r_[np.cos(pitch)*a,-np.sin(pitch)];x=np.array([-np.sin(f),np.cos(f),0.]);R=np.stack((x,np.cross(z,x),z),1)
            low=.0093*np.sin(pitch)+.0106*np.cos(pitch);tip=.0093*np.cos(pitch)+.0106*np.sin(pitch)       # lowest and foremost finger edge from the grip site
            for back in(.000,.008,.016,.024,.032):
                for side in(0.,):
                    g2=o['axis']+(o['r']+.65*reach)*e-back*a+side*s;L=slab-g2;hit=((L@a<tip-.002)&(L@a>-.03)&(abs(L@s)<(.024 if wide==0 else .012))).sum()
                    if hit<6:continue
                    # A flat hand under a low handle has little room below. Press only as deep as the palm allows, at least 9 mm.
                    p=np.r_[g2,c[2]+low]-off*x;free=(p+R@np.array([0,0,-.031]))[2]-.0322*np.cos(pitch)-b-.003;down=min(.026,c[2]-b-.004,free)
                    if down<.009:continue
                    q=p-[0,0,down]
                    # Come in high above the ledge if there is room, otherwise slide in flat just above it, under the handle.
                    base_gap=room(up,q,R,wide);high=min(base_gap,room(up,p+[0,0,.014],R,wide));flat=min(base_gap,room(up,p+[0,0,.004],R,wide));over,g=(.014,high)if high>=least else(.004,flat)
                    key=str(round(np.rad2deg(da)))+(''if wide==0 else' one finger');best[key]=max(best.get(key,0),round(g*1000,1))
                    if g<least:continue
                    out.append(dict(p=p,R=R,down=down,over=over,gap=g,da=float(da),pitch=float(pitch),hit=int(hit),wide=wide))
    out.sort(key=lambda a:-(min(a['gap'],.015)+.0004*min(a['hit'],12)-.004*abs(a['da'])-.004*abs(a['pitch']-.5)-.003*(a['wide']>0)));note['poses']=len(out);note['gaps_mm']=best;return out
def choose(P,o,b,q,p0,R0,z0,note,work=90000):
    G=solid(P,o,b);A=poses(G,o,b,note);r=plan.Router(G,z0,q);why=[];r.limit=arm.WORK[0]+work
    try:
        A=A[:120];C=[(a,R)for a in A for first in(plan.nearest(a['R'],R0),)for R in(first,first@np.diag([-1.,-1.,1.]))]
        if not C:note['why']='no clear hand pose at the ledge';return None
        hover=r.ends(q,[(a['p']+[0,0,a['over']],R,a['wide'])for a,R in C]);press=r.ends(q,[(a['p']-[0,0,a['down']],R,a['wide'])for a,R in C]);ok=[i for i in range(len(C))if not hover[i]and not press[i]]
        note['reachable']=len(ok)
        if not ok:
            from collections import Counter;note['why']=dict(Counter([str(h)for h in hover]+[str(h)for h in press]));return None
        for i in ok[:14]:
            a,R=C[i];way,w=r.go(q,p0,R0,a['p']+[0,0,a['over']],R,a['wide'],vertical=False,checked=True)
            if way is not None:note['pose']=dict(open=a['wide'],gap=round(a['gap'],4),da=round(a['da'],2),pitch=round(a['pitch'],2),limit=round(way['limit'],2),tried=ok.index(i)+1);return dict(a,R=R,way=way)
            why.append(w[-1]if w else None)
        note['why']=why[:6]
    except plan.Exhausted:note['why']='planning work limit reached'
    return None
def accepts(text):return ' '.join(text.lower().strip(' .').split())in('press down the lever to turn on the electric kettle','turn on the electric kettle','press the lever to turn on the electric kettle')
def run(text,v,send,grab,budget):
    log=[];r=dict(log=log,tries=[])
    if not accepts(text):return dict(r,reason='unsupported instruction')
    h=Hand(v,send,budget,log);h.close=1.
    try:
        S=see.Scene();S.add(v,h.q,'left')
        for c,f in look(grab,'start',('right','wrist')):S.add(f,h.q,c)
        z0=h.s['base'][2]
        for attempt in range(4):
            note={};r['tries'].append(note);P,C,U=S.points();b=see.counter(P,U);note['counter']=b
            if b is None:raise Stop('no counter')
            p,R=h.pose();o=locate(P,b,np.array([.36,-.06])if attempt==0 else o['axis'],note)
            best=choose(P,o,b,h.q,p,R,z0,note)if o else None
            if best is None:
                if attempt>=2:raise Stop('no ledge or no clear way')
                goal=np.array([.24,(-.22,.22)[attempt],1.36]);h.follow(goal,R,'park',tol=.02)
                for c,f in look(grab,'park%d'%attempt,('left','right','wrist')):S.add(f,h.q,c)
                if o is None:o=dict(axis=np.array([.36,-.06]))
                continue
            h.close=float(best['wide']==0)
            for i,(a,A)in enumerate(best['way']['way']):
                last=i==len(best['way']['way'])-1
                if not h.follow(a,A,'over'if last else'approach',tol=.004 if last else .012,rot=.05,cap=.022 if last else .035)and not last:raise Stop('approach stalled')
            # Press straight down. The ledge may be a little farther in or out than seen, so a miss is repeated deeper and shifted.
            e=np.r_[np.cos(o['bearing']),np.sin(o['bearing']),0.]
            for k,(shift,deep)in enumerate(((0.,1.),(-.008,1.25),(.008,1.25),(0.,1.5))):
                top=best['p']+[0,0,best['over']]+shift*e;floor=b+.0045+(best['p'][2]-o['contact'][2])
                if k:h.follow(top,best['R'],'lift',tol=.006)
                goal=best['p']-[0,0,best['down']*deep]+shift*e;goal[2]=max(goal[2],floor)
                h.follow(goal,best['R'],'press',tol=.0025,cap=.010,slack=16)
                for _ in range(6):
                    p,R=h.pose();h.tick(np.clip(goal-[0,0,.012]-p,-.03,.03),np.clip(Rot.from_matrix(best['R']@R.T).as_rotvec(),-.1,.1),'hold')
                note.setdefault('press',[]).append([round(shift,3),round(float(h.pose()[0][2]-goal[2]),4)])
            h.follow(best['p']+[0,0,.05 if best['over']>.01 else .004]-(.05 if best['over']>.01 else .10)*best['R'][:,2],best['R'],'leave',tol=.02);p,R=h.pose()
            S=see.Scene()
            for c,f in look(grab,'again%d'%attempt,('left','right','wrist')):S.add(f,h.q,c)
        raise Stop('attempts used')
    except NoView as e:return dict(r,reason='missing camera: '+str(e),steps=h.n)
    except Stop as e:return dict(r,reason=str(e),steps=h.n)
    except Done:return dict(r,reason='native end',steps=h.n)
