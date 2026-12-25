"""Vessels carried by a handle: kettle, pan, pot. A graspable bar or wall is measured in RGB-D, held near the line of the centre of mass,
carried without tilting and set down on a free burner. Inputs: instruction, RGB-D of the robot's cameras, calibration, proprioception.
Planning is limited by counted motion checks (plan.WORK), never by a clock."""
import re
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan,pick,stove,knob
from pick import Stop,Done
FLIP=np.diag([-1.,-1.,1.])
HIGH=dict(kettle=.20,pan=.06,pot=.13,saucepan=.09)          # usual heights in metres
# ---------- the vessel ----------
def standing(S,note):
    """Compact things on level counter: height map blobs whose surroundings are flat at counter height."""
    P,C,U=S.points();b=see.counter(P,U);note['counter']=b;out=[]
    if b is None:return out
    H,_,_=S.bev(b+.42);edge=note['front']=see.front(H,b)
    for m in see.blobs(H,b,.012,.40,60):
        i,j=np.nonzero(m);x=see.xy(i,j);w=np.ptp(x,axis=0)
        if w.max()>.50 or w.max()<.09 or x[:,0].max()>1.02 or x[:,0].min()<.165:continue
        r=nd.binary_dilation(m,iterations=7)&~nd.binary_dilation(m,iterations=2)&np.isfinite(H)
        flat=float((abs(H[r]-b)<.004).mean())if r.sum()>20 else 0.
        k=pick.cells_to_points(P,m,b+.006,b+.42,1);p=P[k]
        if len(p)<60:continue
        out.append(dict(pts=p,keep=~k,support=b,area=int(m.sum()),rgb=C[k],flat=flat,high=float(np.quantile(p[:,2],.99)-b),size=w.tolist(),mask=m,edge=edge))
    note['things']=[[*np.median(o['pts'],0).round(3).tolist(),round(o['high'],3),np.round(o['size'],2).tolist(),round(o['flat'],2)]for o in out];return out
def geometry(S,o,noun,com):
    """How well the measured shape fits: usual height and width, level counter all around, a bar over the body that a hand can close on, near the front edge."""
    t=HIGH.get(noun,.12);z=-1.5*min(2.,max(0.,abs(np.log(max(o['high'],.01)/t))-.30)/.55)-3.*max(0.,max(o['size'])-.38)/.1-2.*max(0.,.95-o['flat'])-1.5*max(0.,.08-min(o['size']))/.04
    z-=.8*min(1.5,max(0.,com[0]-o['edge']-.33)/.15)      # what is used stands in front, appliances and jars stand along the wall
    if z<-3.:return z,None
    n={};G=handles(o,rest(S,o),com,n,tilts=(0.,),yaws=8,count=90);h=None
    if G:g=G[0];h=(g['run'],round(g['lever'],3),round(g['under']/max(.02,o['high']),2),round(g['score'],2));z+=min(1.,max(0.,g['score']-.5))*(1. if g['lever']<.05 else .6)
    else:z-=.6
    return z,h
def behind_knobs(rows,s,c):
    """Does a thing stand on the cooktop, judged by the knob rows? They run along the cooktop's front edge or on the panel behind it."""
    for r in rows or():
        K=np.array([see.tob(s,k)for k in r['world']])
        if len(K)<4:continue
        x=float(np.median(K[:,0]));y0,y1=K[:,1].min()-.07,K[:,1].max()+.07;d=c[0]-x
        if y0<c[1]<y1 and(-.62<d<0. if r['kind']=='back'else -.02<d<.62):return True
    return False
def inside(cook,w,m=.03):
    """Is a world point on the cooktop measured before?"""
    if cook is None:return False
    p=see.tob(cook['at'],np.r_[w[:2],0.])[:2];return cook['x0']+m<p[0]<cook['x1']-m and cook['y0']+m<p[1]<cook['y1']-m
def which(S,c,noun,judge,note,s,tracks,cook,last=None,rows=()):
    """The candidate with the best mean evidence over all looks. A place on the cooktop is never the one on the counter, from whatever base place it is seen."""
    out=[]
    for o in c:
        com=centre(o);w=see.tow(s,np.r_[com,0.])[:2]
        if inside(cook,w)or behind_knobs(rows,s,com):out.append((-9.,o,None));continue
        t=next((t for t in tracks if np.linalg.norm(t['w']-w)<.085),None)
        if t is None:t=dict(w=w,z=[],m=[]);tracks.append(t)
        z,h=geometry(S,o,noun,com);t['w']=w;t['z'].append(z);t['h']=h;out.append((0.,o,t))
    live=[(o,t)for a,o,t in out if t is not None];val=lambda t:float(np.mean(t['z']))+(float(np.clip(np.mean(t['m']),-6,6))/3. if t['m']else 0.)+(.25 if last is not None and np.linalg.norm(t['w']-last)<.085 else 0.)
    if judge is not None and len(live)>1:      # pictures are asked only where the shape leaves a doubt
        r=sorted(live,key=lambda a:-val(a[1]))[:3]
        for o,t in r:
            if val(t)<val(r[0][1])-1.2 or t['m']and len(r)>1 and val(r[0][1])-val(r[1][1])>.8:continue
            if val(r[0][1])-val(r[1][1])>1.2:break
            try:m=ask(S,o,noun,judge)
            except(RuntimeError,OSError,ValueError)as e:note['judge_error']=repr(e)[:80];break
            if m is not None:t['m'].append(m)
    note['which']=[[*np.round(t['w'],2).tolist(),round(val(t),2),round(t['z'][-1],2),t.get('h'),[round(m,1)for m in t['m']]]for o,t in live]
    if not live:return None,-9.
    o,t=max(live,key=lambda a:val(a[1]));return(o,val(t))if val(t)>-3.5 else(None,-9.)
def ask(S,c,noun,judge):
    import names
    o=[]
    for w in S.views[::-1]:
        T,K=w['T'],w['K'];p=(see.tow(S.ref,c['pts'])-T[:3,3])@T[:3,:3];p=p[p[:,2]>.05]
        if len(p)<15:continue
        uv=p@K.T;uv=uv[:,:2]/uv[:,2:];h,q=w['depth'].shape;k=((uv>1)&(uv<[q-2,h-2])).all(1)
        if k.mean()<.6:continue
        a=uv[k].round().astype(int);vis=abs(w['depth'][a[:,1],a[:,0]]-p[k,2])<.02
        if vis.mean()<.35:continue
        o.append(float(judge(names.crop(w['rgb'],uv[k][vis],224,1.6,40),[noun],'score')[0]))
        if len(o)>=2:break
    return float(np.mean(o))if o else None
def centre(src):
    """Middle of the lower body, a stand-in for the centre of mass. Handles and spouts are thin and count little."""
    P=src['pts'];lo=src['support'];h=np.quantile(P[:,2],.99)-lo;q=P[P[:,2]<lo+.62*h][:,:2]
    if len(q)<30:q=P[:,:2]
    g=np.unique(np.floor(q/.008).astype(int),axis=0);w=(q.min(0)//.008).astype(int)
    m=np.zeros(np.ptp(g,axis=0)+9,bool);m[tuple((g-g.min(0)+4).T)]=True;m=nd.binary_fill_holes(nd.binary_closing(m,iterations=3));m2=nd.binary_opening(m,iterations=3);m=m2 if m2.sum()>40 else m
    return (np.argwhere(m).mean(0)-4+g.min(0)+.5)*.008
def handles(src,scene,com,note,tilts=(0.,.35,-.35,.7,-.7,1.05,-1.05),yaws=12,least=3,beyond=0.,count=220):
    """Hand poses whose open fingers pass on both sides of something 4 to 58 mm thick, with free fingers and palm.
    A bar that runs on through both sides of the pads and a small lever arm to the centre of mass are preferred."""
    X=plan.thin(src['pts'],.0035);near=scene[np.linalg.norm(scene-X.mean(0),axis=1)<.45];A=np.vstack((X,plan.thin(near,.006)));top=float(np.quantile(X[:,2],.99));lo=src['support']
    seeds=X[X[:,2]>lo+(.012 if beyond else max(.028,.25*(top-lo)))]
    if beyond:seeds=seeds[np.linalg.norm(seeds[:,:2]-com,axis=1)>beyond]      # a pan is held by what sticks out of its wall
    g=np.random.default_rng(0);seeds=seeds[g.permutation(len(seeds))[:120 if beyond else count]];out=[];n=len(X);tried=0
    from scipy.spatial import cKDTree
    small=cKDTree(X).query_ball_point(seeds,.041);wide=cKDTree(A).query_ball_point(seeds,.205);small=[X[i]-s for i,s in zip(small,seeds)];wide=[(np.sort(i),s)for i,s in zip(wide,seeds)];cut=[int((i<n).sum())for i,_ in wide];wide=[A[i]-s for i,s in wide]
    for yaw in np.arange(yaws)*np.pi/yaws:
        for tilt in tilts:
            R=plan.frame(yaw,tilt)
            for k_,s in enumerate(seeds):
                d=small[k_]@R;tried+=1
                bar=(abs(d[:,1])<.012)&(abs(d[:,0])<.036)&(abs(d[:,2])<.010)
                if bar.sum()<least:continue
                x=d[bar,0];zt=float(d[bar,2].min());a,c=x.min(),x.max()
                if c-a>.058:continue
                mid=(a+c)/2;D=wide[k_]@R;n1=cut[k_]
                for deep in(.022,.013):
                    site=np.array([mid,0.,zt+deep]);E=D-site
                    grip=E[:n1][(abs(E[:n1,1])<.0106)&(abs(E[:n1,0])<.040)&(E[:n1,2]>-.030)&(E[:n1,2]<.0093)]
                    if len(grip)<least:continue
                    w=float(np.ptp(grip[:,0]))
                    if w>.058:continue
                    bad=False
                    for k,(l,h)in enumerate(arm.hand_parts(plan.OPEN)):
                        m=.004 if k==0 else .0025
                        if((E>l-m)&(E<h+m)).all(1).sum()>1:bad=True;break
                    if bad:continue
                    p=s+R@site;q=E[:n1];run=[bool(((q[:,1]*u>.014)&(q[:,1]*u<.036)&(abs(q[:,0])<max(w/2,.004)+.007)&(abs(q[:,2]+deep)<.014)).sum()>=2)for u in(1,-1)]
                    arm_=p[:2]-com;lever=float(np.linalg.norm(arm_));along=abs(float(arm_@R[:2,1]))
                    if p[2]+(-R[2,2])*-.0093<lo+.006:continue
                    sc=.35*sum(run)-.5*w/.05-.22*abs(tilt)-3.2*lever-1.2*along+.25*(deep>.02)+.6*min(1.,(p[2]-lo)/max(.05,top-lo))
                    out.append(dict(p=p,R=R,width=max(w,.004),score=float(sc),yaw=float(yaw),tilt=float(tilt),under=float(p[2]-lo),top=float(top-p[2]),lever=lever,run=sum(run),hit=[0,0,0]));break
    out.sort(key=lambda a:-a['score']);keep=[]
    for a in out:
        if all(np.linalg.norm(a['p']-b['p'])>.018 or abs(a['yaw']-b['yaw'])>.2 or abs(a['tilt']-b['tilt'])>.2 for b in keep):keep.append(a)
        if len(keep)>=70:break
    note['handles']=len(out);note['best']=[[*a['p'].round(3).tolist(),round(a['width'],3),round(a['yaw'],2),a['tilt'],round(a['lever'],3),a['run'],round(a['score'],2)]for a in keep[:4]];return keep
def rest(S,src,r=.011):
    """Scene points that are not on the vessel."""
    from scipy.spatial import cKDTree
    P=S.points()[0];return P[cKDTree(src['pts']).query(P,distance_upper_bound=r)[0]>r]
# ---------- routes ----------
def brush(X,way,p0,R0):
    """Measured vessel points that an open hand would touch on its way in. The planner's scene leaves the vessel out."""
    a,A=p0,R0;worst=0;X=plan.thin(X,.006)
    for b,B in way:
        n=max(1,int(np.ceil(max(np.linalg.norm(b-a)/.02,Rot.from_matrix(B@A.T).magnitude()/.15))));v=Rot.from_matrix(B@A.T).as_rotvec()
        for k in range(1,n+1):
            f=k/n;worst=max(worst,sum(plan.touching(X,a+(b-a)*f,Rot.from_rotvec(v*f).as_matrix()@A,plan.OPEN,.0,.0)))
        a,A=b,B
    return worst
def reachable(h,src,P,G,places,note,work=9000,limit=6,at=None):
    """First clear route to a handle, over base places near the vessel (or near at, the place of its handle)."""
    p,A=h.pose();t=plan.WORK[0];z0=h.s['base'][2];scene=P;tally={};m=np.median(src['pts'],0)[:2]if at is None else np.asarray(at,float)[:2]
    def tell(k):tally[k]=tally.get(k,0)+1
    for off in places:
        a=m-off
        if not(.30<a[0]<.88 and np.hypot(*a)<.90):continue
        d=np.array([off[0],off[1],0.])
        if not plan.shift_ok(scene,d,h.q,z0):tell('shift');continue
        r=plan.Router(scene-d,z0,h.q);n=0
        for g in G[:40]:
            if plan.WORK[0]-t>work:note.update(work=1,tally=tally);return None
            q=g['p']-d;first=plan.nearest(g['R'],A)
            for R in(first,first@FLIP):
                bad=r.end(h.q,q,R,plan.OPEN);up=((0.,0.,.10),)
                if not bad:
                    lifted=lambda W:next((b for b in(r.end(h.q,q+w,R,max(.02,g['width']))for w in W)if b),None);bad=lifted(up)
                    if bad:up=((0.,0.,.035),(-.13,0.,.06));bad=lifted(up)and'lifted '+bad
                if bad:tell(bad);continue
                n+=1;way,why=r.go(h.q,p,A,q,R,plan.OPEN,vertical=False)
                if way is None:tell('route');note['last']=why[:4];continue
                if brush(src['pts']-d,way['way'],p,A)>5:tell('brush');continue
                note['tally']=tally;return dict(g=g,R=R,way=way,off=np.array(off,float),up=up)
            if n>=limit:break
    note['tally']=tally;return None
def box(src,g,R):
    low=src['pts'].copy();low[:,2]=src['support'];X=np.vstack((src['pts'],low));L=(X-g['p'])@R;return L.min(0)-.004,L.max(0)+.004,L
def level(L,A):
    """Payload box upright in the room, whatever the lean of the hand that holds it: a box in the axes of a leaning hand reaches below the real foot."""
    x=np.r_[A[:2,0],0.];x/=max(1e-9,np.linalg.norm(x));z=np.array([0,0,-1.]);M=A.T@np.stack((x,np.cross(z,x),z),1);X=L@M;lo,hi=X.min(0)-.004,X.max(0)+.004;lo[2]=max(lo[2],-.03);return lo,hi,M
TURNS=(0,.4,-.4,.8,-.8,1.2,-1.2,1.7,-1.7,2.3,-2.3,3.1)
def clear_of(h,L,A,targets):
    """Targets with their headings. With knobs on the cooktop's own surface the vessel, spout included, is put so that a hand still fits between it and the knobs:
    heading first, then up to 5 cm further back."""
    K=getattr(h,'keep',None)
    if getattr(h,'lane',None):return lanes(h,L,A,targets,h.lane)
    if K is None or not len(K):return[(xy,top,TURNS)for xy,top in targets]
    K=np.array([see.tob(h.s,k)[:2]for k in K]);X=L[::max(1,len(L)//500)];o=[]
    for i,(xy,top)in enumerate(targets):
        for dx in(0.,.025,.05):
            g=[]
            for dy in TURNS:
                Y=(X@(Rot.from_rotvec([0,0,dy]).as_matrix()@A).T)[:,:2];Y=Y-(Y.min(0)+Y.max(0))/2+xy+[dx,0];g.append(float(np.linalg.norm(Y[:,None]-K[None],axis=2).min()))
            c=[1.+min(.15,v)*30 for v in g]
            for lo in sorted({round(x,1)for x in c},reverse=True)[:3]:o.append((-lo+.3*i+8*dx,xy+np.array([dx,0.]),top,[t for t,x in zip(TURNS,c)if round(x,1)==lo]))
    o.sort(key=lambda a:a[0]);return[(a[1],a[2],a[3])for a in o[:40]]
def lanes(h,L,A,targets,lane):
    """Knobs on a panel behind the cooktop: the hand comes to the knob of a burner over the cooktop, beside what stands on that burner.
    The vessel is put up to 5 cm to the other side and turned so that this lane stays free. lane: [(burner, its knob or None)] in the world frame."""
    X=L[::max(1,len(L)//500)];o=[]
    for i,(xy,top)in enumerate(targets):
        w=see.tow(h.s,np.r_[xy,0.])[:2];j=int(np.argmin([np.linalg.norm(w-s)for s,_ in lane]))
        if lane[j][1]is None or np.linalg.norm(w-lane[j][0])>.12:o.append((.3*i,xy,top,list(TURNS)));continue
        ky=float(see.tob(h.s,lane[j][1])[1]);s=1. if xy[1]>=ky else-1.
        for d in(0.,.03,.05):
            g=[]
            for dy in TURNS:
                Y=(X@(Rot.from_rotvec([0,0,dy]).as_matrix()@A).T)[:,:2];Y=Y-(Y.min(0)+Y.max(0))/2+xy+[0,s*d];g.append(float(np.abs(Y[:,1]-ky).min()))
            c=[int(min(.08,v)/.02)for v in g]
            for lo in sorted(set(c),reverse=True)[:2]:o.append((-.6*lo+.3*i+6*d,xy+np.array([0.,s*d]),top,[t for t,x in zip(TURNS,c)if x==lo]))
    o.sort(key=lambda a:a[0]);return[(a[1],a[2],a[3])for a in o[:40]]
def away(h,points,far=.34):
    """The hand ends well away from what was set down (world points on it): if the arm did not get there, the base steps back."""
    p=h.pose()[0];X=np.array([see.tob(h.s,np.asarray(w,float))for w in points]);d=lambda s:float(np.linalg.norm(X-(p-[s,0,0]),axis=1).min())
    if d(0.)>far:return 0.
    s=next((s for s in(.14,.20,.26,.32,.40)if d(s)>far),.40);h.drive(np.array([-s,0.]),'step away');return s
def level_put(h,P,L,places,targets,note,work=9000):
    """Base place, turn about the vertical and route that set the held vessel down on one of the targets (xy, height). No tilting."""
    p,A=h.pose();t=plan.WORK[0];z0=h.s['base'][2];load=level(L,A);why={}
    for off in places:
        d=np.array([off[0],off[1],0.]);r=None
        for xy,top,turns in clear_of(h,L,A,targets):
            e=xy-d[:2]
            if not(.26<e[0]<.84 and np.hypot(*e)<.86):continue
            r=r or plan.Router(P-d,z0,h.q)
            for dy in turns:
                if plan.WORK[0]-t>work:note['no_put']=why;return None
                R1=Rot.from_rotvec([0,0,dy]).as_matrix()@A;Y=L@R1.T;mid=(Y[:,:2].min(0)+Y[:,:2].max(0))/2;under=-float(Y[:,2].min());p1=np.r_[e-mid,top+under+.012]
                bad=r.end(h.q,p1,R1,.03)
                if bad:why[bad]=why.get(bad,0)+1;continue
                way,w=r.go(h.q,p,A,p1,R1,.03,load)
                if way is None:why[str(w[-1][2])if w else'?']=why.get(str(w[-1][2])if w else'?',0)+1;continue
                return dict(way=way,p=p1,R=R1,off=np.array(off,float),xy=np.array(xy),turn=dy)
    note['no_put']=why;return None
def free(P,spots,radius,b,note):
    """Burners with nothing standing within the vessel's own radius. P leaves out the vessel itself. A small shift away from a neighbour is allowed."""
    o=[];grate=min(k['top']for k in spots)          # every burner of a cooktop has one height, so a higher one is covered by something
    for k in spots:
        Q=P[(P[:,2]>grate+.014)&(P[:,2]<b+.45)];best=None;W=P[(P[:,2]<grate+.014)&(P[:,2]>b-.05)]
        for dx in(0.,-.02,.02,-.04,.04,-.055):
            for dy in(0.,.02,-.02,.04,-.04,.055,-.055):
                x=k['xy']+[dx,dy];c=float(np.sort(np.linalg.norm(Q[:,:2]-x,axis=1))[min(3,len(Q)-1)])if len(Q)>3 else 1.;v=min(c-radius,.03)-.35*np.hypot(dx,dy)
                if best is None or v>best[0]+1e-6:best=(v,x,c)
        w=W[np.linalg.norm(W[:,:2]-best[1],axis=1)<.06];dark=1-min(1.,len(np.unique(np.floor(w[:,:2]/.01),axis=0))/100.)      # a place that is not seen may be covered
        # Something round with a rim lies there and the place looks clear inside it: raised points on most sides within 17 cm.
        q=Q[:,:2]-k['xy'];d=np.linalg.norm(q,axis=1);k_=(d<.17)&(d>.03);sides=len(np.unique((np.arctan2(q[k_,1],q[k_,0])//(np.pi/6)).astype(int)))
        if sides>=8:note.setdefault('covered',[]).append([*k['xy'].round(3).tolist(),sides]);continue
        if best[2]>radius+.006:o.append((best[0]-.06*(k.get('col')==0)-.25*max(0.,dark-.25)+.25*max(0.,k['s'])-.25*abs(best[1][0]-.52),best[1],min(k['top'],grate+.006)))
    o.sort(key=lambda a:-a[0]);note['free']=[[*x.round(3).tolist(),round(t-b,3)]for _,x,t in o];return[(x,t)for _,x,t in o]
SIDE=sorted([(x,y)for x in(0.,-.08,-.16)for y in np.arange(-.96,.97,.12)if abs(y)>.01 or x<=0],key=lambda a:abs(a[1])+1.5*abs(a[0]))
def straight(h,way,stage,last_tol=.006,hold=None,cap=.028):
    for i,(a,A)in enumerate(way):
        last=i==len(way)-1;ok=h.follow(a,A,stage+(' end'if last else''),tol=last_tol if last else .014,cap=.020 if last else cap,hold=hold)
        if not ok and not last:
            if hold is None:remember(h,a)
            raise Stop(stage+' stalled')
    return ok
def remember(h,goal):
    """Something not seen holds the arm. Points are noted on the side of the links that was to move on, so that the next route keeps away from there."""
    p,_=h.pose();d=goal-p;l=np.linalg.norm(d)
    if l<.012:return
    d=d/l;X=[a+(b-a)*t+d*(r+e)+[0,0,h.s['base'][2]]for a,b,r in arm.capsules(h.q)[2:]for t in(.2,.5,.8)for e in(.006,.022)];h.ghosts=np.vstack((getattr(h,'ghosts',np.zeros((0,3))),see.tow(h.s,np.array(X))))
def scene_of(h,P):
    G=getattr(h,'ghosts',None);return P if G is None or not len(G)else np.vstack((P,see.tob(h.s,G)))
def go_back(h):
    """Out of a stalled route: towards the start posture, straight in the joints."""
    q0=h.q.copy();n=max(2,int(np.ceil(np.abs(arm.START-q0).max()/.25)))
    for k in range(1,n+1):
        p,A=arm.chain(q0+(arm.START-q0)*k/n)[:2]
        if not h.follow(p+[0,0,h.s['base'][2]],A,'go back',tol=.05 if k<n else .03,rot=.3 if k<n else .15,cap=.04,slack=6)and k>1:break
def cooktop(S,h,src,note,rep,spots):
    """Burners and outline of the cooktop, kept in the world frame. src is left out of the measurement."""
    skip=[]
    if src is not None:x,m=src['pts'][:,:2],np.median(src['pts'],0)[:2];skip=[(m,float(np.quantile(np.linalg.norm(x-m,axis=1),.98))+.05)]
    b,fp=stove.burners(S,note,skip,see.tob(h.s,np.r_[h.home,0.])[1])
    if not b:return None
    spots[:]=[dict(k,world=see.tow(h.s,np.r_[k['xy'],0.])[:2])for k in b];rep['burners']=len(b)
    return dict(at={k:np.array(h.s[k])for k in('base','quat')},**{k:float(fp[k])for k in('x0','x1','y0','y1')})
def fetch(noun,h,v,grab,judge,rep,spots=None):
    """Finds the vessel, takes it by a handle and lifts it. Returns the held state."""
    S=see.Scene();S.add(v,h.q,'left');looks=0;grabs=0;unsure=0;tracks=[];cook=None;last=None;counter=steps(rep['text'])[0]['src']=='counter'if rep.get('text')else False
    h.drive(np.array([-.16,0.]),'step back');pick.seen(S,h,grab,'start')      # a wider view, and the hand no longer hides the same places
    while True:
        if S.views and not rep.get('panel_rows'):rep['rows']=knob.rows_of(S,h.s,rep)      # the knobs, as long as nothing stands before them
        if rep.get('rows')and not rep.get('rows_checked'):      # handles of drawers and doors hang lower than knobs
            P_,_,U_=S.points();b_=see.counter(P_,U_)
            if b_ is not None:rep['rows']=[r for r in rep['rows']if r['kind']!='front'or np.median([w[2]for w in r['world']])>b_-.17];rep['rows_checked']=True
        note={};rep['tries'].append(note);S.rebase(h.s);c=standing(S,note);src=None
        src,val=which(S,c,noun,judge,note,h.s,tracks,cook if counter else None,last,rep.get('rows')if counter else())
        if spots is not None and not spots and src is not None:
            cook=cooktop(S,h,src,note,rep,spots)
            if counter and cook is not None and inside(cook,see.tow(h.s,np.r_[centre(src),0.])[:2]):      # the sentence takes it from the counter, so what stands on the cooktop is another vessel
                note['on_cooktop']=centre(src).round(3).tolist();n4=note['off_stove']={};src,val=which(S,c,noun,None,n4,h.s,tracks,cook,None,rep.get('rows'))
                if src is not None:spots[:]=[];cook=cooktop(S,h,src,note,rep,spots)or cook
        if src is not None and val<-.2 and unsure<2:      # nothing here fits well: look from elsewhere before moving to a doubtful thing
            unsure+=1;looks+=1;pick.survey(S,h,grab,unsure-1,note,dict(source='counter'));continue
        if src is None:
            if looks>=4 or not pick.survey(S,h,grab,looks,note,dict(source='counter')):raise Stop('no vessel found')
            looks+=1;continue
        com=centre(src);note['centre']=com.round(3).tolist()
        last=rep['seen_at']=see.tow(h.s,np.r_[com,0.])[:2]
        if not rep.get('stood')and(abs(com[1])>.32 or com[0]>.62 or com[0]<.40):      # stand so that the vessel is near and on the outer side, the cooktop on the other
            o=np.array([np.clip(com[0]-.52,-.16,0.),np.sign(com[1])*max(0.,abs(com[1])-.20)]);rep['stood']=o.round(3).tolist()
            if np.hypot(*o)>.04:h.travel(o,'to the vessel');pick.seen(S,h,grab,'front');rep.setdefault('came',com.tolist());continue
        h.settle();P=scene_of(h,rest(S,src));G=handles(src,P,com,note)
        best=reachable(h,src,P,G,sorted(SIDE,key=lambda o:np.hypot(o[0]*1.5,o[1])),note)if G else None
        if best is None:
            if looks>=4:raise Stop('no reachable handle')
            near=np.array([min(0.,com[0]-.55),com[1]])          # stand in front of it and look again, then from the side
            if looks==0 and abs(com[1])>.25:h.travel(np.clip(near,-.9,.9),'to the vessel');pick.seen(S,h,grab,'front')
            else:pick.survey(S,h,grab,looks,note,dict(source='counter'))
            looks+=1;continue
        if np.hypot(*best['off'])>.01:
            wc=see.tow(h.s,np.r_[com,0.])[:2];h.travel(best['off'],'to the vessel');pick.seen(S,h,grab,'near%d'%grabs);looks+=1
            if looks<=6:
                note['moved']=best['off'].tolist();S.rebase(h.s);n2=note['after']={};c=standing(S,n2);w=see.tob(h.s,np.r_[wc,0.])[:2]      # where it stands in the room: the base may have stopped short
                c=[o for o in c if np.linalg.norm(centre(o)-w)<.08]
                if not c:
                    if looks>=5:raise Stop('vessel lost after the base shift')
                    note['lost']=w.round(3).tolist();continue
                src=min(c,key=lambda o:np.linalg.norm(centre(o)-w));com=centre(src)
        # A close look from above with the hand camera makes a thin handle dense enough to measure.
        try:close=hover(S,h,src,com,grab,note,grabs)
        except Stop as e:
            if'stalled'not in str(e):raise
            note['looked_down']=str(e);go_back(h);close=False
        if close:
            S.rebase(h.s);c=[o for o in standing(S,note.setdefault('close',{}))if np.linalg.norm(centre(o)-com)<.08]
            if c:src=min(c,key=lambda o:np.linalg.norm(centre(o)-com));com=centre(src)
        h.settle();P=scene_of(h,rest(S,src));n3=note['final']={};G=handles(src,P,com,n3);best=reachable(h,src,P,G,[(0.,0.)],n3,limit=14)or reachable(h,src,P,G,[(0.,.06),(0.,-.06),(-.06,0.),(-.06,.08),(-.06,-.08),(0.,.12),(0.,-.12)],n3)
        if best is None:
            if looks>=6:raise Stop('no route to a handle')
            looks=max(looks,2);pick.survey(S,h,grab,2+looks%2,note,dict(source='counter'));looks+=1;continue
        if np.hypot(*best['off'])>.01:h.travel(best['off'],'small shift');S.rebase(h.s);continue
        g=best['g'];near=np.linalg.norm(src['pts'][:,:2]-g['p'][:2],axis=1)<.17
        if near.mean()<.985 and near.sum()>200:src=dict(src,pts=src['pts'][near]);note['cut']=round(float(near.mean()),2)      # a neighbour that touches the vessel
        note['grasp']={k:(np.round(g[k],3).tolist()if k=='p'else round(float(g[k]),3))for k in('p','width','yaw','tilt','lever','under','run')};grabs+=1
        try:ok=straight(h,best['way']['way'],'approach')
        except Stop as e:
            if'stalled'not in str(e)or grabs>=3:raise
            note['stalled']=str(e);go_back(h);S=again(h,grab,'stalled%d'%grabs);continue
        if not ok and h.log[-1]['error_mm']>14:
            p,A=h.pose();h.follow(p-A[:,2]*.10,A,'back out',tol=.02);h.follow(np.r_[h.pose()[0][:2],max(h.pose()[0][2],1.3)],A,'rise',tol=.03);S=again(h,grab,'blocked%d'%grabs)
            if grabs>=3:raise Stop('approach blocked')
            continue
        h.grip(1,30,'close');held=h.gap();note['held_mm']=round(1000*held,1);good=held>.0025;lim=max(.002,.4*held)
        L=box(src,g,best['R'])[2]
        if good:
            p,A=h.pose()
            try:h.follow(p+[0,0,.03],A,'lift',tol=.012,cap=.010,hold=lim);[h.follow(p+w,A,'lift',tol=.015,cap=.018,hold=lim)for w in best['up']]
            except Stop as e:
                if str(e)!='slipped':raise
                good=False
        if good:
            S2=see.Scene();pick.seen(S2,h,grab,'lift%d'%grabs,hold=(L.min(0),L.max(0)));Q=S2.points()[0];x=src['pts'];up=x[(x[:,2]>src['support']+.03)&(x[:,2]<g['p'][2]-.05)] if g['under']>.09 else x[x[:,2]>src['support']+.02]
            up=plan.thin(up if len(up)>30 else x,.012);T=__import__('scipy.spatial',fromlist=['x']).cKDTree(Q);left=float((T.query(up)[0]<.008).mean());note['left_behind']=round(left,2);good=left<.35
        if good:return dict(L=L,src=src,g=g,S=S,lim=lim,held=held,S2=S2)
        note['failed']='not held';h.grip(0,12,'reopen');p,A=h.pose();h.follow(np.r_[p[:2],max(p[2]+.12,1.30)],A,'rise',tol=.03);S=again(h,grab,'retry%d'%grabs);looks=max(looks,1)
        if grabs>=3:raise Stop('vessel not held')
def again(h,grab,tag):return pick.seen(see.Scene(),h,grab,tag)
def hover(S,h,src,com,grab,note,k):
    p,A=h.pose();top=float(np.quantile(src['pts'][:,2],.99));P=scene_of(h,S.points()[0]);r=plan.Router(P,h.s['base'][2],h.q);n=0
    for up in(.17,.22):
        for yaw in(np.pi/2,np.pi/2+.6,np.pi/2-.6,0.):
            R=plan.nearest(plan.frame(yaw,0.),A);c=np.r_[com,0.]-.0*R[:,1];x=np.array([c[0],c[1],min(top+up,1.42)])
            for d in(0.,.05,.10):          # a high look far out would straighten the arm: come nearer to the robot instead
                y=x-[d,0,0];q=arm.solve(arm.START,y-[0,0,h.s['base'][2]],R,n=120)[0]
                if q[3]<-1.35:break
            else:continue
            x=y
            if r.end(h.q,x,R,plan.OPEN):continue
            way,_=r.go(h.q,p,A,x,R,plan.OPEN)
            if way is None:continue
            straight(h,way['way'],'look down',.02);S.add(grab('down%d_wrist'%k,camera='wrist'),h.q,'wrist');n+=1;break
        if n:break
    note['looked_down']=n;return n>0
def shelter(h,P,L,top,lim,rep):
    """Raise the held vessel above everything low and pull it in before the base moves: up and in, or in first and then up, where the arm has more height."""
    p,A=h.pose();under=-float((L@A.T)[:,2].min());r=plan.Router(P,h.s['base'][2],h.q);load=level(L,A);z=max(p[2],top+under)
    for zz in(z,z-.03,z-.06,z-.09):
        if zz<p[2]-.005:continue
        for x in(.36,.40,.44,.48):
            for y in(np.clip(p[1],-.25,.25),0.,np.clip(p[1],-.4,.4)):
                b=np.array([min(x,max(p[0],.34)),y,zz])
                for W in([np.r_[p[:2],zz],b],[np.r_[p[:2],min(zz,p[2]+.05)],np.r_[b[:2],min(zz,p[2]+.05)],b],[np.r_[b[0],p[1],min(zz,p[2]+.02)],np.r_[b[0],p[1],zz],b]):
                    q,c=h.q,p
                    for w in W:
                        q=r.leg(q,c,A,w,A,.03,load)[0]if q is not None and np.linalg.norm(w-c)>.004 else q;c=w
                    if q is not None and q[3]<-1.1:
                        for i,w in enumerate(W):h.follow(w,A,'raise held'if i<len(W)-1 else'pull in',tol=.02,cap=.022,hold=lim)
                        rep['raised_to']=round(float(h.pose()[0][2]-under),3);return True
    rep['shelter']='only raised';h.follow(np.r_[p[:2],p[2]+.08],A,'raise held',tol=.03,cap=.02,hold=lim);return False
def travel_held(h,off,lim):
    h.travel(off,'carry base')
    if h.gap()<lim:raise Stop('dropped')
def toward(h,targets):
    """Base shifts, those first that bring a free burner in front of the held vessel, where the arm is bent and the way is short."""
    y=float(np.clip(h.pose()[0][1],-.25,.25));G=[(a,b)for a in(0.,-.06,-.12,-.18)for b in np.arange(-.96,.97,.08)]
    c=lambda o:min(1.5*max(0.,abs(t[0]-o[0]-.54)-.04)+max(0.,abs(t[1]-o[1]-.5*y)-.5*abs(y)-.05)+.10*i for i,(t,_)in enumerate(targets))+.25*np.hypot(*o)
    return sorted(G,key=c)
def set_down(h,st,targets_world,rep,grab,b,stage='put'):
    """targets_world: [(world xy, height)]. Same place first, then with the base moved."""
    L,lim=st['L'],st['lim'];S=st['S'];note=rep.setdefault(stage,{})
    def scene():
        S.rebase(h.s);P=S.points()[0];x=see.tob(h.s,st['world'])
        T=__import__('scipy.spatial',fromlist=['x']).cKDTree(x);return P[T.query(P,distance_upper_bound=.012)[0]>.011]      # the vessel is no longer where it stood
    goal=lambda:[(see.tob(h.s,np.r_[w,0.])[:2],z)for w,z in targets_world]
    best=level_put(h,scene(),L,[(0.,0.)],goal(),note)
    if best is None:
        shelter(h,scene(),L,b+.24,lim,note);best=level_put(h,scene(),L,toward(h,goal()),goal(),note,16000)
        if best is None and stage=='put':      # something hangs low over the cooktop: nearer to the front edge, still over the burner
            M=see.yawmat(h.s['quat'])[:2,0];targets_world=[(w-M*d,z)for d in(.05,.085,.11)for w,z in targets_world];note['nearer']=True;best=level_put(h,scene(),L,toward(h,goal()),goal(),note,16000)
        for k in range(4):
            if best is None or np.hypot(*best['off'])<.012:break
            note.setdefault('offs',[]).append(best['off'].round(3).tolist());travel_held(h,best['off'],lim);best=level_put(h,scene(),L,[(0.,0.),(0.,.05),(0.,-.05),(-.05,0.),(0.,.10),(0.,-.10),(-.08,0.),(-.08,.1),(-.08,-.1)]if k else[(0.,0.),*SIDE],goal(),note)
        if best is None or np.hypot(*best['off'])>.012:raise Stop('no clear way to set the vessel down')
    note.update(at=best['xy'].round(3).tolist(),turn=best['turn']);ok=straight(h,best['way']['way'],'carry',.006,lim,.026)
    note['error_mm']=h.log[-1]['error_mm']
    if not ok and h.log[-1]['error_mm']>45:raise Stop('set down stalled')
    # Lower until the support carries it: the hand stops following the reference.
    p,A=h.pose();h.follow(p-[0,0,.014],A,'touch down',tol=.004,cap=.004,slack=4)
    return best
def rise(h,A,stage,top=1.36):
    """Up and back towards the robot, no higher than the arm can go without straightening."""
    p,_=h.pose()
    for d in(.10,.16,.22):
        for z in(max(p[2]+.10,top),max(p[2]+.06,top-.08),p[2]+.05):
            g=np.r_[max(.30,p[0]-d),p[1],z];q,e,r,l=arm.solve(h.q,g-[0,0,h.s['base'][2]],A,n=150)
            if e<.02 and r<.1 and l>.03 and q[3]<-1.15:return h.follow(g,A,stage,tol=.03,cap=.035)
    return h.follow(np.r_[max(.30,p[0]-.16),p[1],p[2]+.02],A,stage,tol=.03,cap=.035)
def let_go(h,g):
    h.grip(0,14,'release');p,A=h.pose();b=-A[:,2]
    h.follow(p+b*.10,A,'leave',tol=.02,cap=.02);p,A=h.pose();rise(h,A,'leave up')
# ---------- sentence ----------
def steps(text):
    from split import split
    r=split(text);return None if r['unparsed']else r['steps']
def accepts(text):
    s=steps(text);return bool(s)and s[0]['do']=='move'and s[0]['item']=='kettle'and s[0]['src']in(None,'counter')and s[0]['dst']in('burner','stove')
def kettle_to_burner(h,v,grab,judge,rep,noun='kettle'):
    """The step for a host: leaves the hand empty and clear. rep['burner_world'] is where the vessel stands, for a knob skill."""
    spots=[];rep['tries']=[];st=fetch(noun,h,v,grab,judge,rep,spots);src,S=st['src'],st['S'];S.rebase(h.s);st['world']=see.tow(h.s,src['pts']);b=src['support']
    if not spots:      # the held vessel may have hidden the cooktop from the first places: look once more
        b_,_=stove.burners(st['S2'],rep.setdefault('late',{}),(),see.tob(h.s,np.r_[h.home,0.])[1]);spots[:]=[dict(k,world=see.tow(h.s,np.r_[k['xy'],0.])[:2])for k in b_]
    if not spots:raise Stop('no burner found')
    R_=rep.get('rows')or();h.keep=None if any(k['kind']!='top'and len(k['world'])>3 for k in R_)else next((k['world']for k in R_ if k['kind']=='top'and len(k['world'])>3),None)
    rep['spots_world']=[np.round(k['world'],3).tolist()for k in spots]
    for k in spots:k['xy']=see.tob(h.s,np.r_[k['world'],0.])[:2]
    h.lane=None;back=next((k for k in R_ if k['kind']=='back'and len(k['world'])>3),None)
    if back is not None:      # which knob belongs to which burner, by the usual order of such a row
        kn=[see.tob(h.s,w)for w in back['world']];h.lane=[]
        for k in spots:
            pr=knob.layout(kn,knob.nearest(kn,k['xy'],'back'),'back');h.lane.append((k['world'],np.array(back['world'][int(np.argmax(pr))])if len(pr)and pr.max()>.5 else None))
        rep['lanes']=[None if b is None else np.round(b,3).tolist()for _,b in h.lane]
    L=st['L'];A=st['g']['R'];Y=L@A.T;r=float(np.quantile(np.linalg.norm(src['pts'][:,:2]-centre(src),axis=1),.95));rep['radius']=round(r,3)
    P=rest(S,src);t=free(P,spots,r,b,rep)
    if not t:t=free(P,spots,.8*r,b,rep)
    if not t:raise Stop('no free burner')
    o=set_down(h,st,[(see.tow(h.s,np.r_[x,0.])[:2],z)for x,z in t],rep,grab,b);let_go(h,st['g']);rep['burner_world']=see.tow(h.s,np.r_[o['xy'],min(z for _,z in t)]).tolist();return rep
def run(text,v,send,grab,budget,judge=None):
    log=[];rep=dict(text=text,steps=[],log=log);k=[0]
    if not accepts(text):return dict(rep,reason='not routed')
    h=pick.Hand(v,send,budget,log)
    def g(name,camera='left'):k[0]+=1;return grab('s%d_%s'%(k[0],name),camera=camera)
    try:kettle_to_burner(h,v,g,judge,rep);g('after','left');g('after','right');rep['reason']='vessel set down'
    except Stop as e:
        rep['reason']=str(e)
        try:g('end','left');g('end','right')
        except Exception:pass
    except Done:rep['reason']='native end'
    rep['used']=h.n;return rep
