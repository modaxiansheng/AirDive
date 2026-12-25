"""One transfer of one object, made from casa_pick/skill.py (0cc82de1) for use as a step of a sequence.
Changes: work limit instead of a clock; counter as source; cutting board, basin and running water as destination;
candidates compared with the usual look of the noun; the caller owns the hand, so several transfers share one episode."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Rot
import k_arm as arm,k_see as see,k_plan as plan,k_look as looks
from pick import Stop,Done
def cells_to_points(P,m,lo,hi,grow=1):
    if grow:m=nd.binary_dilation(m,iterations=grow)
    i=((P[:,0]-see.X0)/see.CELL).astype(int);j=((P[:,1]-see.Y0)/see.CELL).astype(int)
    k=(i>=0)&(i<see.NX)&(j>=0)&(j<see.NY)&(P[:,2]>lo)&(P[:,2]<hi);k[k]=m[i[k],j[k]];return k
# ---------- what and where, from geometry and the relations named in the text ----------
def choose(S,cands,phrase,ground,note):
    if not cands:return None
    P,C,U=S.points()
    for c in cands:c['rgb']=C[~c['keep']]if'keep'in c else[]
    # The same thing can be found twice, on its own and as a coloured patch in a dish. One entry is kept.
    one=[]
    for c in sorted(cands,key=lambda c:not c.get('nested')):
        if all(np.linalg.norm(np.median(c['pts'],0)[:2]-np.median(y['pts'],0)[:2])>.035 for y in one):one.append(c)
    cands=one
    if len(cands)==1:note['look']=[looks.score(cands[0],phrase)];return None if note['look'][0]is not None and note['look'][0]<.08 else cands[0]
    note['cands']=len(cands);x=looks.choose(cands,phrase,note)
    if x is None:      # colour and length do not decide: size, colour and the frozen model together, over small things
        import enclose
        small=[c for c in cands if looks.extent(c['pts'])[1]<.12][:8]
        if small and any(a is not None and a>.35 for a in(looks.score(c,phrase)for c in small))or(small and ground is not None):x=enclose.pick_one(S,small,phrase,ground,note)
    return x
def pans(H,U2,b):
    """Deep or raised round dishes. Measured plates rise at most 22 mm from floor to rim, pans 28 mm or more."""
    return [d for d in see.flat_dishes(H,U2,b,.004,.16,.060,(.012,.10),.20)if d['floor']>b+.016 or d['rim']-d['floor']>.026]
def source(S,leg,ground,note):
    P,C,U=S.points();b=see.counter(P,U);note['counter']=b
    if b is None:return None
    H,U2,C2=S.bev(b+.40);kind=leg['source'];c=[]
    if kind=='plate':
        pp=pans(H,U2,b)
        for d in see.discs(H,b):
            if d['foods'] and all(np.linalg.norm(d['center']-x['center'])>.07 for x in pp):
                m=max(d['foods'],key=lambda x:x.sum());lo=max(d['floor']+.004,d['rim']-.004)
                k=cells_to_points(P,m,lo,b+.25,2);c.append(dict(pts=P[k],keep=~k,support=d['floor'],area=int(m.sum())))
    elif kind in('sink','drawer'):
        note['recess']=[];note['centres']=[]
        e0=see.front(H,b);HB,UB,_=S.bev(b-.012)     # below the counter only, so a tap above the basin hides nothing
        for r in see.recess(HB,UB,b,kind,e0):
            if kind=='drawer' and r['floor']>b-.12:continue
            cap=r['floor']+max(.05,.55*(b-r['floor'])) if kind=='drawer' else b-.012
            note['recess'].append([round(r['floor']-b,3),round(r['area'],3)]);note['centres'].append(see.xy(*np.nonzero(r['region'])).mean(0).round(3).tolist());note.update(drawers=note['centres'])if kind=='drawer'else None;edge=nd.binary_erosion(r['region'],iterations=1)
            for m in see.blobs(np.where(nd.binary_dilation(r['region'],iterations=1)&(HB<cap),HB,np.nan),r['floor'],.008,.26,8):
                i,j=np.nonzero(m);inside=edge[m].mean();size=max(np.ptp(i),np.ptp(j))*see.CELL
                rise=np.nanmax(HB[m])-r['floor']
                if inside<.6 or size>.36 or rise<.010:continue
                hi=see.top_of(P,cells_to_points(P,m,r['floor']+.005,b+.20,0),r['floor']+.005)+.003 if kind=='sink' else min(cap,np.nanmax(HB[m])+.004)
                k=cells_to_points(P,m,r['floor']+.005,hi,1);x=dict(pts=P[k],keep=~k,support=r['floor'],area=int(m.sum()))
                if len(x['pts'])>=20 and all(np.linalg.norm(np.median(x['pts'],0)-np.median(y['pts'],0))>.03 for y in c):c.append(x)
        if kind=='drawer':
            # One object seen past the hand or the front panel can arrive in pieces.
            out=[]
            for x in sorted(c,key=lambda x:-x['area']):
                y=next((y for y in out if np.sqrt(((x['pts'][:,None,:2]-y['pts'][None,:,:2])**2).sum(-1)).min()<.025 and np.ptp(np.vstack((x['pts'],y['pts']))[:,:2],axis=0).max()<.32),None)
                if y is None:out.append(x)
                else:y.update(pts=np.vstack((x['pts'],y['pts'])),keep=x['keep']&y['keep'],area=x['area']+y['area'])
            c=out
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
    elif kind=='counter':
        for m in see.blobs(H,b,.010,.34,12):
            i,j=np.nonzero(m);x=see.xy(i,j)
            if max(np.ptp(i),np.ptp(j))*see.CELL>.34 or x[:,0].max()>1.0:continue
            k=cells_to_points(P,m,b+.005,b+.34,1);c.append(dict(pts=P[k],keep=~k,support=b,area=int(m.sum())))
        c+=nested(S,P,C,H,b,leg['item'])
    c=[x for x in c if len(x['pts'])>=20];note['sources']=[[*np.median(x['pts'],0).round(3).tolist(),x['area']]for x in c]
    # Things that already lie where this or an earlier step put something are not picked again.
    for a,r in leg.get('_done',[]):a=see.tob(S.ref,np.r_[a,0.])[:2];c=[x for x in c if np.linalg.norm(np.median(x['pts'],0)[:2]-a)>r]
    if leg['destination']=='cutting board':
        for d in boards(H,U2,b):c=[x for x in c if np.linalg.norm(np.median(x['pts'],0)[:2]-d['mid'])>.55*np.sqrt(d['area'])]
    note['free_sources']=len(c)
    if leg.get('other'):
        c=[x for x in c if np.median(x['pts'][:,2])<x['support']+.05]      # a tool that lies, not one standing in a crock
        return looks.pair(c,leg['item'],leg['other'],note)
    return choose(S,c,leg['item'],ground,note)
def nested(S,P,C,H,b,item):
    """An object lying in an open vessel on the counter: the patch in its usual colour, cut out of the vessel."""
    if not any(w in looks.COLOUR for w in looks.words(item)):return[]
    k=(P[:,2]>b+.006)&(P[:,2]<b+.34)&(P[:,0]<1.0)&(abs(P[:,1])<1.0);i=np.nonzero(k)[0]
    if not len(i):return[]
    good=np.array([looks.colour(C[a:a+1],item)for a in i])>.5;g=np.zeros(H.shape,bool);p=P[i[good]]
    if len(p)<20:return[]
    a=((p[:,0]-see.X0)/see.CELL).astype(int).clip(0,see.NX-1);c=((p[:,1]-see.Y0)/see.CELL).astype(int).clip(0,see.NY-1);g[a,c]=True
    lab,n=nd.label(nd.binary_opening(nd.binary_closing(g,iterations=2),iterations=1));out=[]
    for t in range(1,n+1):
        m=lab==t;x=see.xy(*np.nonzero(m))
        if m.sum()<30 or max(np.ptp(x,axis=0))>.30:continue
        q=np.zeros(len(P),bool);q[i[good]]=True;q&=cells_to_points(P,m,b+.006,b+.34,1)
        if q.sum()<20:continue
        z=P[q,2];lo=float(np.quantile(z,.03));out.append(dict(pts=P[q],keep=~q,support=max(b,lo-.004),area=int(m.sum()),nested=True))
    return out
def boards(H,U,b):
    """Level rectangular plates 6 to 50 mm above the counter. Things lying on one keep it whole. The spot is the freest place near its middle."""
    out=[];ok=np.isfinite(H)&(U>.93)&(H>b+.005)&(H<b+.052)
    for z in np.arange(b+.006,b+.050,.003):
        lab,n=nd.label(nd.binary_closing(np.pad(ok&(abs(H-z)<.0035),8),iterations=6)[8:-8,8:-8]&~(np.isfinite(H)&(H<z-.0035)))   # bridges a tool lying across
        for t,sl in enumerate(nd.find_objects(lab),1):
            m=lab[sl]==t
            if m.sum()*see.CELL**2<.018:continue
            m=np.pad(m,3);f=nd.binary_fill_holes(nd.binary_closing(m,iterations=3));q=see.xy(*np.nonzero(f));best=9.
            for a in np.arange(0,np.pi/2,.06):
                y=q@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]);e=np.ptp(y,axis=0)+see.CELL;best,side=min((best,side if best<9 else e),(float(e.prod()),e),key=lambda x:x[0])
            A=f.sum()*see.CELL**2
            if A/best<.72 or side.min()<.13 or side.max()>.56 or A>.17 or m.sum()/f.sum()<.35:continue
            g=np.zeros(H.shape,bool);g0=[sl[0].start-3,sl[1].start-3];ii,jj=np.nonzero(f);ii+=g0[0];jj+=g0[1];v=(ii>=0)&(ii<see.NX)&(jj>=0)&(jj<see.NY);g[ii[v],jj[v]]=True
            ring=nd.binary_dilation(g,iterations=4)&~nd.binary_dilation(g,iterations=1)&np.isfinite(H)
            if ring.sum()<20 or (H[ring]>z+.0035).mean()>.30 or (H[ring]<z-.003).mean()<.45:continue      # a plate or tray has a raised rim, a board does not
            free=nd.distance_transform_edt(g&~(np.isfinite(H)&(H>z+.012)))*see.CELL;mid=see.xy(ii[v],jj[v]).mean(0);X=see.xy(*np.indices(H.shape))
            w=np.where(free>.03,np.minimum(free,.06)-.8*np.linalg.norm(X-mid,axis=-1),-9);u=np.unravel_index(w.argmax(),w.shape)
            if w.max()<-1:continue
            x=dict(center=see.xy(*u),r=float(min(free[u],.08)),floor=float(z),rim=float(z),area=float(A),mid=mid)
            if all(np.linalg.norm(x['mid']-y['mid'])>.08 for y in out)or not out:out.append(x)
    return out
def basin(S,b,at=None):
    """The basin floor, near its middle or, when a point is given, below that point."""
    HB,UB,_=S.bev(b-.012);r=see.recess(HB,UB,b,'sink',see.front(S.bev(b+.40)[0],b))
    if not r:return None
    r=max(r,key=lambda x:x['area'])if at is None else min(r,key=lambda x:np.linalg.norm(see.xy(*np.nonzero(x['region']))-at,axis=1).min());c=see.xy(*np.nonzero(r['region']))
    if at is not None:return dict(center=np.asarray(at,float),r=.03,floor=r['floor'],rim=b,under=True)if np.linalg.norm(c-at,axis=1).min()<.04 else None
    D=nd.distance_transform_edt(np.pad(r['region'],1))[1:-1,1:-1]*see.CELL;u=np.unravel_index(D.argmax(),D.shape)
    return dict(center=see.xy(*u),r=float(min(.06,D[u])),floor=r['floor'],rim=b)
def destination(S,leg,ground,note,src=None):
    P,C,U=S.points();b=see.counter(P,U)
    if b is None:return None
    H,U2,C2=S.bev(b+.40);kind=leg['destination'];c=[]
    if kind in('sink','under water'):
        x=basin(S,b,leg.get('at'));c=[x]if x else[]
    elif kind=='cutting board':c=boards(H,U2,b)
    elif kind=='pan':
        for d in pans(H,U2,b):c.append(dict(center=d['center'],r=d['r'],floor=d['floor'],rim=d['rim']))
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
    for x in c:
        a=np.linspace(0,2*np.pi,24,endpoint=False);x['pts']=np.c_[x['center'][0]+.7*x['r']*np.cos(a),x['center'][1]+.7*x['r']*np.sin(a),np.full(24,x['floor'])]
    note['destinations']=[[*np.round(x['center'],3).tolist(),round(x['r'],3),round(x['floor']-b,3),round(x['rim']-b,3)]for x in c]
    if len(c)>1:c=[max(c,key=lambda x:x.get('area',0))]if kind=='cutting board'else c
    if len(c)>1:note['ambiguous']=len(c)
    return c[0]if len(c)==1 else None
# ---------- joint choice of grasp, route, placement and base offset ----------
def offsets(goalpts):
    """Small sideways and backward base shifts. The base never drives forward into the counter."""
    o=[(0.,0.)]+[(x,y)for x in(0.,-.08,-.16)for y in np.arange(-.60,.61,.12)if abs(y)>.01 or x<0]
    return sorted(o,key=lambda a:np.hypot(*a))
WORK=24000    # about two minutes on a free server core (200 checks per second measured), counted in motion checks and not in seconds
def options(src,P,dst,q,p0,R0,z0,note,limit=16,work=WORK,trace=None):
    t=plan.WORK[0];scene=P[src['keep']];G=plan.grasps(src['pts'],src['support'],plan.thin(scene,.006),tilts=(0.,.35,-.35,.7,-.7,1.,-1.));G=[g for g in G if sum(g['hit'])<=2]
    slim=looks.extent(src['pts'])[1]
    if slim>.045:G=[g for g in G if g['width']>.30*slim]or G      # a bulky thing is held by its body, not by a leaf or a stalk
    note['grasps']=len(G);note['why']=[]
    best={}
    for g in G:best.setdefault((round(g['yaw'],2),round(g['tilt'],2)),g)
    G=sorted(best.values(),key=lambda g:-g['score'])
    if not G:return None
    from collections import Counter
    for off in offsets(None):
        d=np.array([off[0],off[1],0.]);a=np.median(src['pts'],0)[:2]-off
        if not(.28<a[0]<.90 and np.hypot(*a)<.92):continue
        if dst is not None:
            e=dst['center']-off
            if not(.22<e[0]<.90 and np.hypot(*e)<.92):continue
        r=plan.Router(scene-d,z0,q);tally=Counter();n=0
        for g in G:
            if plan.WORK[0]-t>work:note['work']=1;return None
            first=plan.nearest(g['R'],R0)
            for R in(first,first@np.diag([-1.,-1.,1.])):
                bad=r.end(q,g['p']-d,R,plan.OPEN) or (r.end(q,g['p']-d+[0,0,src.get('lift',.07)],R,max(.02,g['width'])) and 'lifted')
                if bad:tally[bad]+=1;continue
                n+=1;way,why=r.go(q,p0,R0,g['p']-d,R,plan.OPEN,vertical=False)
                if way is None:tally['pick route']+=1;note['last_pick']=why[:5];continue
                if dst is None:return dict(g=g,R=R,way=way,off=off,place=None)
                put,why=puts(r,way['q'],g,R,src,dst,d)
                if put is None:tally['place']+=1;note['last_place']=why;break
                return dict(g=g,R=R,way=way,off=off,place=put)
            if n>=limit:break
        note['why'].append([off,dict(tally)])
        if trace:print(plan.WORK[0]-t,off,dict(tally),note.get('last_pick'),note.get('last_place'),flush=True)
    return None
def puts(r,q,g,R,src,dst,d,cap=99):
    """Release poses over the destination. Unseen lower parts are taken down to the measured support."""
    base=src['support']-src.get('hidden',0.);low=src['pts'].copy();low[:,2]=base
    X=np.vstack((src['pts'],low));L=(X-g['p'])@R;lo,hi=L.min(0)-.003,L.max(0)+.003;lo[2]=max(lo[2],-.028)
    seen=(src['pts']-g['p'])@R;load=(np.maximum(lo,seen.min(0)-.02),hi);why=[];routes=0
    yaw=np.arctan2(R[1,0],R[0,0]);up=plan.frame(yaw,0.)
    if np.trace(up.T@R)<np.trace((up@np.diag([-1.,-1,1])).T@R):up=up@np.diag([-1.,-1.,1.])
    lean=[plan.frame(np.pi/2+a,t)for t in(1.0,1.2,.8,.6)for a in(0.,.35,-.35)]if dst.get('under')else[]
    tops=(.05,.09,.13,.17)
    if lean:      # the outlet may stand over the wall between two basins: then hold above that wall, still below the outlet
        c=dst['center']-d[:2];near=r.P[np.hypot(*(r.P[:,:2]-c).T)<.06];near=near[near[:,2]<dst['rim']+.02];top=(near[:,2].max()if len(near)else dst['floor'])-dst['floor']
        tops=tuple(h for h in(top+.02,top+.05,top+.09,.05,.09,.13)if h>=min(top+.012,.05)and h>top)if top>.03 else tops
    for base_R in lean or((R,)if abs(g['tilt'])<.1 else(plan.frame(yaw,.35*np.sign(g['tilt'])),up,R)):
        base_R=plan.nearest(base_R,R)
        for dyaw in((0,)if lean else(0,.6,-.6,1.2,-1.2)):
            R1=Rot.from_rotvec([0,0,dyaw]).as_matrix()@base_R;Y=L@R1.T;away=(Y.min(0)+Y.max(0))/2;under=-Y[:,2].min()
            for h in(tops if lean else(.03,.07,.12)if dst["rim"]-dst["floor"]>.10 else(.012,.030,.055)):
                p1=np.r_[dst['center']-d[:2]-away[:2],dst['floor']+under+h]
                bad=r.end(q,p1,R1,max(.02,g['width']))
                if bad:why.append(bad);continue
                way,w=r.go(q,g['p']-d,R,p1,R1,max(.02,g['width']),load,lift=src.get('lift',.07))
                if way is None:
                    why=w[:6];routes+=1
                    if routes>=cap:return None,why
                    break
                for u in(p1+[0,0,.30],p1+[0,0,.24],p1+[-.16,0,.22],p1+[-.22,0,.16]):
                    if r.leg(way['q'],p1,R1,u,R1,plan.OPEN,tolerate=6)[0]is not None:return dict(way=way,p=p1,R=R1,exit=u,drop=h),None
                why=['exit']
    return None,why
# ---------- feedback execution ----------
class Hand:
    def __init__(self,v,send,budget,log):
        self.v=v;self.s={k:v[k]for k in('hand','opening','base','quat','arm','rot')};self.send=send;self.budget=budget;self.n=0;self.log=log
        self.q=arm.solve(arm.START,*self.pose(rel=True),pull=.02)[0];self.free=np.zeros(7)
        self.close=0.;self.home=np.array(v['base'][:2],float)
    def pose(self,rel=False):
        p=see.tob(self.s,self.s['hand']);return (p-[0,0,self.s['base'][2]]if rel else p),see.handrot(self.s)
    def settle(self):
        """The estimate follows the controller's posture term at every step (arm.track), so nothing is to be done."""
        return self.q
    def gap(self):return float(self.s['opening'])*.08
    def tick(self,dp,dr,stage,base=None):
        if self.n>=self.budget:raise Stop('budget')
        if base is None:dp,dr=self.push(np.asarray(dp,float),np.asarray(dr,float))
        else:self.last=None
        cmd={'action.end_effector_position':np.clip(np.asarray(dp)/.05,-1,1),'action.end_effector_rotation':np.clip(np.asarray(dr)/.5,-1,1),
             'action.gripper_close':np.array([float(self.close)]),'action.control_mode':np.array([0. if base is None else 1.]),'action.base_motion':np.zeros(4)if base is None else np.asarray(base,float)}
        done,s=self.send(cmd,stage);self.n+=1;self.s={k:s[k]for k in self.s}
        self.q,self.free=arm.track(self.q,self.free,*self.pose(rel=True))
        if self.n%4==0 or done:      # the estimate must explain the measured hand; if a stop led it astray, start afresh
            p,R=self.pose(rel=True);x,X=arm.chain(self.q)[:2]
            if np.linalg.norm(x-p)>.004 or np.linalg.norm(Rot.from_matrix(X@R.T).as_rotvec())>.03:
                c=[arm.solve(q0,p,R,n=k)for q0,k in((self.q,59),(arm.START,120))];c=[a for a in c if a[1]<.004 and a[2]<.03]
                if c:self.q=min(c,key=lambda a:np.abs(a[0]-self.q).max())[0];self.free=np.zeros(7)
        if done:raise Done('native end')
    calm=True;last=None
    def push(self,dp,dr):
        """The command that makes the hand really move as wanted. The robot's controller ignores that a push also turns the hand and a turn also shifts it,
        which with a stretched arm ends in slow swinging of some centimetres. The published inertia of the arm gives that coupling, so it is undone here;
        speed is measured from the last two poses. Same limits per step as before."""
        if not self.calm:return dp,dr
        p,R=self.pose();v=np.zeros(6)if self.last is None else np.r_[p-self.last[0],Rot.from_matrix(R@self.last[1].T).as_rotvec()]/.05;self.last=(p.copy(),R.copy())
        U,S,V=np.linalg.svd(arm.coupling(self.q));kv=2/np.sqrt(150.);u=V.T@((U.T@(.75*np.r_[dp,dr]-kv*v))/np.maximum(S,.10))+kv*v;m=max(1.,abs(u[:3]).max()/.05,abs(u[3:]).max()/.5);return u[:3]/m,u[3:]/m
    def follow(self,p1,R1,stage,tol=.006,rot=.06,cap=.032,hold=None,slack=30):
        """Track a straight line with a moving reference. Reports stall, never assumes arrival."""
        p,R=self.pose();a,A=p.copy(),R.copy();L=np.linalg.norm(p1-a);th=Rot.from_matrix(R1@A.T).as_rotvec();ang=np.linalg.norm(th)
        w0,a0,s0=p1.copy(),a.copy(),{q:np.array(self.s[q])for q in('base','quat')}      # the base gives way a little under load; the goal stays where it is in the room
        n=max(1,int(np.ceil(max(L/cap,ang/.10))));k=0;acc=np.zeros(3);best=9.;still=0;t=0
        while True:
            g=self.s['base'][:2]-s0['base'][:2]
            if np.abs(g).max()>.0004:p1,a=see.tob(self.s,see.tow(s0,w0)),see.tob(self.s,see.tow(s0,a0))
            p,R=self.pose();e=np.linalg.norm(p1-p);w=np.linalg.norm(Rot.from_matrix(R1@R.T).as_rotvec())
            if k>=n and e<tol and w<rot:break
            f=min(1.,k/n);ref=a+(p1-a)*f
            if np.linalg.norm(ref-p)<.06 or k==0:k=min(n,k+1)
            f=k/n;ref=a+(p1-a)*f;RR=Rot.from_rotvec(th*f).as_matrix()@A
            d=ref-p;acc=np.clip(acc*.9+.15*d,-.02,.02)if k>=n else np.zeros(3)
            dr=Rot.from_matrix(RR@R.T).as_rotvec()
            self.tick(np.clip(1.15*d+acc,-.05,.05),np.clip(1.1*dr,-.4,.4),stage);t+=1
            if hold is not None and self.gap()<hold:self.note(stage,t,p1,'slipped');raise Stop('slipped')
            score=e+.1*w
            if score<best-.0012 or k<n:best=min(best,score);still=0 if score<=best+1e-9 or k<n else still+1
            else:still+=1
            if still>=14 or t>n+slack+60:self.note(stage,t,p1,'stall');return False
        self.note(stage,t,p1,'ok');return True
    def note(self,stage,t,goal,res):
        p,R=self.pose();self.log.append(dict(stage=stage,steps=t,error_mm=round(1000*float(np.linalg.norm(goal-p)),1),gap_mm=round(1000*self.gap(),1),result=res))
    def grip(self,close,n,stage):
        self.close=float(close);p,R=self.pose();last=9.;same=0
        for i in range(n):
            q,A=self.pose();self.tick(np.clip(p-q,-.01,.01),np.clip(Rot.from_matrix(R@A.T).as_rotvec(),-.1,.1),stage)
            g=self.gap();same=same+1 if abs(g-last)<.0004 else 0;last=g
            if same>=4 and i>=7:break
        self.note(stage,i+1,p,'ok')
    def drive(self,off,stage='base'):
        """Closed-loop planar base shift, measured by the base pose."""
        b0=self.s['base'][:2].astype(float).copy();M=see.yawmat(self.s['quat'])[:2,:2];goal=np.asarray(off,float);last=0.;still=0
        for t in range(110):
            x=(self.s['base'][:2]-b0)@M;e=goal-x;d=np.linalg.norm(e)
            if d<.012:break
            v=e/d*np.clip(.235+10.*d,.28,.70);self.tick(np.zeros(3),np.zeros(3),stage,np.r_[v,0.,0.])
            y=(self.s['base'][:2]-b0)@M;still=still+1 if np.linalg.norm(y-x)<.0008 else 0
            if still>12:break
        for _ in range(3):self.tick(np.zeros(3),np.zeros(3),stage,np.zeros(4))
        x=(self.s['base'][:2]-b0)@M;self.log.append(dict(stage=stage,steps=t,moved=x.round(3).tolist(),want=goal.tolist()));return float(np.linalg.norm(goal-x))<.05
    def turn(self,angle,stage='turn'):
        """Closed-loop base rotation to an angle, measured by the base pose."""
        last=self.yaw();still=0
        for t in range(90):
            e=(angle-self.yaw()+np.pi)%(2*np.pi)-np.pi
            if abs(e)<.02:break
            self.tick(np.zeros(3),np.zeros(3),stage,np.r_[0.,0.,np.sign(e)*np.clip(abs(e)*2.5,.18,.8),0.])
            g=((self.yaw()-last+np.pi)%(2*np.pi)-np.pi)*np.sign(e);last=self.yaw();still=still+1 if abs(g)<.0015 else 0
            if still>14:break
        for _ in range(3):self.tick(np.zeros(3),np.zeros(3),stage,np.zeros(4))
        e=(angle-self.yaw()+np.pi)%(2*np.pi)-np.pi;self.log.append(dict(stage=stage,steps=t,left_rad=round(float(e),3)));return abs(e)<.06
    def yaw(self):M=see.yawmat(self.s['quat']);return float(np.arctan2(M[1,0],M[0,0]))
    def travel(self,off,stage='base'):
        """Long sideways moves first back away from the counter front, so an open drawer or a knob is not swept."""
        off=np.asarray(off,float);goal=see.tow(self.s,np.r_[off,0.])[:2];rel=lambda:see.tob(self.s,np.r_[goal,0.])[:2]
        if abs(off[1])>.16:
            self.drive(np.array([min(0.,off[0])-.10,0.]),stage+' back');e=rel();self.drive(np.array([0.,e[1]]),stage+' side')
        return self.drive(rel(),stage)
def look(grab,tag,which=('left','right')):
    out=[]
    for c in which:
        try:out.append((c,grab(tag+'_'+c,camera=c)))
        except TypeError:   # a host whose grab has no camera choice returns its left view
            if c=='left':out.append((c,grab(tag)))
    return out
HOME=np.array([.30,0.,1.32])
def wide():
    """Base places for a loaded hand: up to a metre sideways, a little back, never forward."""
    return sorted([(x,y)for x in(0.,-.08,-.16,-.24)for y in np.arange(-1.08,1.09,.12)],key=lambda a:abs(a[1])+2*abs(a[0]))
def seen(S,h,grab,tag,which=('left','right'),hold=False):
    for c,f in look(grab,tag,which):S.add(f,h.q,c,hold=hold)
    return S
def survey(S,h,grab,k,note,leg):
    """Look again from elsewhere: base turned right and left, hand to one side, wrist camera over a basin."""
    p,R=h.pose()
    if k in(0,1):
        y0=h.yaw();a=(-.6,.6)[k]
        h.follow(np.r_[p[:2],max(p[2],1.34)],R,'raise',tol=.02);h.turn(y0+a);seen(S,h,grab,'turn%d'%k);h.turn(y0,'turn back');seen(S,h,grab,'back%d'%k)
    elif k in(2,3):
        t=np.array([(.22,.26,1.36),(.22,-.26,1.36)][k-2]);h.follow(np.r_[p[:2],t[2]],R,'raise',tol=.02);h.follow(t,R,'park',tol=.02);seen(S,h,grab,'park%d'%k)
    elif note.get('centres')and leg['source']in('sink','drawer'):
        c0=note['centres'][0];up=plan.nearest(plan.frame(np.pi/2,0.),R);h.follow(np.array([np.clip(c0[0],.36,.58),np.clip(c0[1],-.45,.45),1.30]),up,'look down',tol=.03);seen(S,h,grab,'down',('wrist','left','right'))
    else:return False
    return True
def where_to_put(S,src,dst,g,R,h,note,places):
    """Base place and release route for the object now in the hand. src points are those measured before the grasp."""
    h.settle();p,A=h.pose();why={};t=plan.WORK[0]
    for off in places:
        d=np.array([off[0],off[1],0.]);e=dst['center']-d[:2]
        if not(.24<e[0]<.88 and np.hypot(*e)<.90 and abs(e[1])<.62):continue
        pts=(src['pts']-g['p'])@R@A.T+p;z=float(p[2]+src['support']-g['p'][2]);x=dict(src,pts=pts+d,support=z,lift=0.)
        r=plan.Router(S.points()[0]-d,h.s['base'][2],h.q);put,w=puts(r,h.q,dict(g,p=p+d),A,x,dst,d,8 if dst.get('under')else 3)
        if put is not None:return dict(place=put,off=off)
        why['%.2f %.2f'%(off[0],off[1])]=w[:3]
        if len(why)>=26 or plan.WORK[0]-t>WORK//4:break
    note['no_put']=why;return None
def transfer(leg,h,v,grab,ground=None,hold_steps=0):
    """leg: item, source, destination, optional at (xy in the base frame of v). h: the episode's Hand. Raises Done at the native end.
    Near pairs are planned as one motion. Far pairs are picked, carried by the base, seen again and placed."""
    log=h.log;r=dict(leg=leg,log=log,tries=[],stage='parse');begin=h.n;h.current=r
    if 'at'in leg:leg['at_world']=see.tow(v,np.r_[leg['at'],0.])[:2]
    def find(S,note,src0=None):
        S.rebase(h.s)
        if 'at'in leg:leg['at']=see.tob(h.s,np.r_[leg['at_world'],0.])[:2]
        a=src0
        if a is None:
            for k in leg.get('any',(leg['source'],)):      # the sentence names no place: every place is tried again in every new view
                n={};leg['source']=k;a=source(S,leg,ground,n);note.setdefault('searched',{})[k]=n.get('lengths',n.get('look'));note.update(n)
                if a is not None:break
        return a,destination(S,leg,ground,note,a if src0 is None else None)
    looked=0
    def again(S,note):
        nonlocal looked
        aside=[c for c in note.get('drawers',[])if .30<abs(c[1])<1.0]
        if aside and'drawer'in leg.get('any',(leg['source'],))and not r.get('stood'):      # stand in front of an open drawer that is off to the side, clear of its front
            c=min(aside,key=lambda c:abs(c[1]));r['stood']=[round(min(0.,c[0]-.55),3),round(c[1],3)];h.travel(r['stood'],'to the drawer');seen(S,h,grab,'stand');return True
        while looked<5:
            looked+=1
            if survey(S,h,grab,looked-1,note,leg):return True
        return False
    try:
        S=see.Scene();S.add(v,h.q,'left');seen(S,h,grab,'start',('right',))
        for attempt in range(9):
            note={};r['tries'].append(note);src,dst=find(S,note)
            if src is None or(dst is None and looked<5):
                if not again(S,note):raise Stop('no unique source')
                continue
            if r.get('grabs',0)>=3:raise Stop('attempts used')
            h.settle();p,R=h.pose();P=S.points()[0];z0=h.s['base'][2];h.close=0.;far=dst is None or np.linalg.norm(np.median(src['pts'],0)[:2]-dst['center'])>.60
            if dst is None:raise Stop('no unique destination')
            best=None if far else options(src,P,dst,h.q,p,R,z0,note,work=WORK//7)
            if best is None:note['mode']='pick, drive, place';best=options(src,P,None,h.q,p,R,z0,note,work=WORK//2)
            if best is None:
                if not again(S,note):raise Stop('no reachable clear route')
                continue
            g=best['g'];note.update(off=best['off'],grasp=dict(p=g['p'].tolist(),width=g['width'],under=g['under'],yaw=g['yaw'],tilt=g['tilt']),limit=best['way']['limit'])
            for k in(0,1,2):
                if np.hypot(*best['off'])<.01:break
                if k==2:raise Stop('base shift not sufficient')
                note['drove']=h.travel(best['off']);S=seen(see.Scene(),h,grab,'moved%d%d'%(attempt,k));src,dst=find(S,note)
                if src is None:raise Stop('source lost after base shift')
                p,R=h.pose();P=S.points()[0];n2=note['after']={};joint=best['place'];best=None
                if joint and dst is not None:best=options(src,P,dst,h.q,p,R,z0,n2,work=WORK//4)
                if best is None:best=options(src,P,None,h.q,p,R,z0,n2,work=WORK//3)
                if best is None:raise Stop('no route after base shift')
                g=best['g']
            r['stage']='pick';ok=True;r['grabs']=r.get('grabs',0)+1
            for i,(a,A)in enumerate(best['way']['way']):
                last=i==len(best['way']['way'])-1
                ok=h.follow(a,A,'descend'if last else'approach',tol=.005 if last else .012,cap=.022 if last else .035)
                if not ok and not last:raise Stop('approach stalled')
            if not ok and log[-1]['error_mm']>18:
                h.follow(best['way']['way'][-2][0],A,'back out',tol=.02);S=refresh(h,grab,'retry%d'%attempt);continue
            h.grip(1,18,'close');held=h.gap();note['held_mm']=round(1000*held,1)
            lift=best['place']['way']['way'][0]if best['place']else(g['p']+[0,0,max(.10,src.get('lift',0.))],best['R']);good=held>max(.004,.35*g['width'])
            if good:
                try:
                    h.follow(lift[0],lift[1],'lift',tol=.015,cap=.025,hold=max(.0035,.5*held))
                    good=h.gap()>max(.0035,.5*held)
                except Stop as e:
                    if str(e)!='slipped':raise
                    good=False
            if good:
                S2=see.Scene();seen(S2,h,grab,'lift%d'%attempt,hold=True)      # the old place must be empty once the hand is up
                Q=S2.points()[0];m0=np.median(src['pts'],0);left=(np.linalg.norm(Q[:,:2]-m0[:2],axis=1)<.02)&(abs(Q[:,2]-src['pts'][:,2].max())<.008)
                note['remaining']=int(left.sum());good=left.sum()<6
            if not good:
                note['failed']='not held';h.grip(0,12,'reopen');p,R=h.pose()
                h.follow(np.r_[p[:2],max(p[2],best['way']['z'])],R,'rise',tol=.02);S=refresh(h,grab,'retry%d'%attempt);continue
            lim=max(.0035,.45*held);r['stage']='place'
            if best['place']is None:
                p,A=h.pose();z=max(HOME[2],p[2]);h.follow(np.r_[p[:2],z],A,'carry up',tol=.02,cap=.03,hold=lim);h.follow(np.r_[HOME[:2],z],A,'carry in',tol=.02,cap=.03,hold=lim)
                back=see.tob(h.s,np.r_[h.home,0.])[:2];moved=np.linalg.norm(back)>.02
                if moved:h.travel(back,'carry base home')
                if h.gap()<lim:raise Stop('dropped')
                src=dict(src);S=seen(see.Scene()if moved else S2,h,grab,'carry%d'%attempt,hold=True);n3=note.setdefault('put',{});dst=find(S,n3,src)[1]
                for k in(0,1):
                    if dst is not None:break
                    y0=h.yaw();h.turn(y0+(-.6,.6)[k]);seen(S,h,grab,'far%d'%k,hold=True);h.turn(y0,'turn back');dst=find(S,n3,src)[1]
                if dst is None:raise Stop('destination not seen with the object in hand')
                to=where_to_put(S,src,dst,g,best['R'],h,note,wide())
                for k in range(3):
                    if to is None or np.hypot(*to['off'])<.01:break
                    note.setdefault('put_off',[]).append(to['off']);h.travel(to['off'],'carry base')
                    if h.gap()<lim:raise Stop('dropped')
                    seen(S,h,grab,'near%d%d'%(attempt,k),hold=True);dst=find(S,n3,src)[1]
                    if dst is None:raise Stop('destination lost')
                    to=where_to_put(S,src,dst,g,best['R'],h,note,[(0.,0.),(0.,.08),(0.,-.08),(-.08,0.),(0.,.16),(0.,-.16),(-.16,0.),(-.08,.16),(-.08,-.16)])
                if to is None or np.hypot(*to['off'])>.01:raise Stop('no reachable clear placement')
                best['place']=to['place'];w=to['place']['way']['way']
            else:w=best['place']['way']['way'][1:]
            note['drop']=best['place']['drop']
            for i,(a,A)in enumerate(w):
                last=i==len(w)-1;ok=h.follow(a,A,'lower'if last else'carry',tol=.006 if last else .015,cap=.022 if last else .03,hold=lim)
                if not ok and not last:raise Stop('carry stalled')
            if not ok and log[-1]['error_mm']>45:raise Stop('placement stalled')
            if hold_steps:
                p,R=h.pose()
                for _ in range(hold_steps):
                    q,A=h.pose();h.tick(np.clip(p-q,-.02,.02),np.clip(Rot.from_matrix(R@A.T).as_rotvec(),-.1,.1),'hold there')
            h.grip(0,14,'release');r['stage']='retreat';p,R=h.pose()
            h.follow(best['place']['exit']+best_shift(best,p),R,'retreat',tol=.02,cap=.035)
            r['at_last']=see.tow(h.s,np.r_[best['place']['p'][:2],0.])[:2];return dict(r,reason='placed',steps=h.n-begin)
        raise Stop('attempts used')
    except Stop as e:return dict(r,reason=str(e),steps=h.n-begin)
def best_shift(best,p):
    """Keep the planned exit relative to where the hand really released."""
    return p-best['place']['p']
def refresh(h,grab,tag):
    S=see.Scene()
    for c,f in look(grab,tag):S.add(f,h.q,c)
    return S
