"""Pan steps on top of vessel.py: find a pan on the cooktop with its load, hold it by the handle only, tip the load over the lip onto a plate,
bring the pan back to where it stood; lower a pan into a basin. Same inputs and planning limits as vessel.py."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan,pick,stove,vessel
from pick import Stop,Done
def opened(m,r):
    k=int(round(r/see.CELL));D=nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1];return nd.distance_transform_edt(~np.pad(D>k,1))[1:-1,1:-1]<=k+.5 if (D>k).any() else np.zeros_like(m)
def pan_on(S,note):
    """A round open vessel with a wall and one bar sticking out, on the counter or on a grate, empty or loaded.
    At a few support levels: everything higher than the level, holes filled; the part a 4 cm ball fits in is the body, what is left over is the handle."""
    P,C,U=S.points();b=see.counter(P,U);note['counter']=b;out=[]
    if b is None:return out
    H,U2,_=S.bev(b+.26);X=see.xy(*np.indices(H.shape));f=np.isfinite(H)
    for lev in(.012,.022,.032,.042,.052,.062):
        m=f&(H>b+lev)&(H<b+.20);lab,n=nd.label(nd.binary_closing(np.pad(m,4),iterations=2)[4:-4,4:-4]|m,np.ones((3,3)))
        for s,sl in enumerate(nd.find_objects(lab),1):
            k=nd.binary_fill_holes(lab==s)
            if k.sum()*see.CELL**2<.010:continue
            body=opened(k,.040);l2,n2=nd.label(body)
            for t in range(1,n2+1):
                g=l2==t;e=g&~nd.binary_erosion(g);q=X[e]
                if len(q)<30 or np.ptp(q,axis=0).max()>.46:continue
                c,r,err=see.ring_fit(q,.065,.20)
                if c is None or err>.008 or not .30<c[0]<1.0:continue
                R=np.linalg.norm(X-c,axis=-1);cover=float((g&(R<r)).sum()*see.CELL**2/(np.pi*r*r))
                if cover<.62:continue
                same=[o for o in out if np.linalg.norm(c-o['center'])<.6*max(r,o['r'])]
                if any(o['handle']is not None for o in same):continue      # known already; without a handle a higher level may still part it from a grate
                w=H[f&(R>r-.022)&(R<r+.012)];w=w[w>b+lev]
                z=H[f&(R<.80*r)&(H>b-.03)]      # a look past the front edge of the cooktop reaches the floor: that is not the floor of the pan
                if len(w)<25 or len(z)<25:continue
                rim=float(np.quantile(w,.75));floor=float(np.quantile(z,.12));a=H[f&(R>r+.02)&(R<r+.09)];a=a[(a<b+lev+.004)&(a>b-.03)]
                if rim-floor<.012 or len(a)<30:continue
                low=min(float(np.quantile(a,.85)),floor)
                ang=np.arctan2(*(X-c).transpose(2,0,1)[::-1]);sec=((ang+np.pi)/(2*np.pi)*16).astype(int).clip(0,15);ring=[np.nanmax(np.where(f&(sec==u)&(R>r-.03)&(R<r+.015),H,-9))-floor>.6*(rim-floor)for u in range(16)]
                if np.mean(ring)<.55:continue
                h=None;left=k&(R>r+.012)&(R<r+.32);l3,n3=nd.label(left,np.ones((3,3)))
                for u in range(1,n3+1):
                    y=X[l3==u]-c;d=np.linalg.norm(y,axis=1)
                    if np.ptp(d)<.045 or d.min()>r+.05:continue
                    v=y.mean(0)/np.linalg.norm(y.mean(0));wide=np.ptp(np.quantile(y@[-v[1],v[0]],[.04,.96]))
                    if wide<.085 and(h is None or np.ptp(d)>h['long']):h=dict(u=v,long=float(np.ptp(d)),cells=l3==u,wide=float(wide))
                if same and h is None:continue
                out=[o for o in out if not any(o is q for q in same)]
                near=R<r+.012;gm=pick.cells_to_points(P,near|(h['cells']if h else False),low+.006,b+.26,1);p=P[gm]
                food=(np.linalg.norm(p[:,:2]-c,axis=1)<.80*r)&(p[:,2]>floor+.012)
                out.append(dict(pts=p,keep=~gm,rgb=C[gm],support=low,high=float(rim-low),center=np.asarray(c,float),r=float(r),floor=floor,rim=rim,handle=h,food=p[food],size=[2*r,2*r],flat=1.,area=int(g.sum())))
    note['pans']=[[*o['center'].round(3).tolist(),round(o['r'],3),round(o['support']-b,3),round(o['floor']-b,3),round(o['rim']-b,3),None if o['handle']is None else[*o['handle']['u'].round(2).tolist(),round(o['handle']['long'],3)],len(o['food'])]for o in out];return out
def choose_pan(c):
    c=[o for o in c if .024<o['rim']-o['support']<.125]           # plates are lower, blocks and jars are higher
    return max(c,key=lambda o:2.*(o['handle']is not None)+min(1.,len(o['food'])/60)+o['r']*3)if c else None
def grips(o,scene,note):
    """Handle only: nothing of the hand may come nearer to the load than the outer wall."""
    com=o['center'];G=vessel.handles(o,scene,com,note,beyond=o['r']+.014);k=[]
    for g in G:
        if np.linalg.norm(g['p'][:2]-com)<o['r']+.022:continue
        F=o['food']
        if len(F)and sum(plan.touching(F,g['p'],g['R'],plan.OPEN,.012,.012))>0:continue
        k.append(g)
    note['on_handle']=len(k);return k
# ---------- tipping ----------
def lip_way(X,R0,lip,xy,floor,axis,angle,step=.13):
    """Hand poses that turn the vessel about a level axis. Its lip stays over one spot, its lowest point stays just above the plate's rim.
    X is the vessel in the hand frame, lip the point of its rim on the pouring side."""
    n=int(np.ceil(abs(angle)/step));o=[]
    for k in range(n+1):
        R=Rot.from_rotvec(axis*angle*k/n).as_matrix()@R0;q=R@lip;o.append((np.r_[xy-q[:2],floor-float((X@R.T)[:,2].min())],R))
    return o
def tip_plan(h,P,L,o,A,p,plate,note,places,work=12000,angles=(2.15,1.95,1.75)):
    """Base place, heading, pouring side and angle. o: pan in the frame of the moment before the grasp, L its points in the hand frame."""
    z0=h.s['base'][2];t=plan.WORK[0];why={};load=vessel.level(L,A)
    c=(np.r_[o['center'],o['rim']]-o['g']['p'])@o['Rg'];up=np.array([0,0,1.])@o['Rg'];X=plan.thin(L,.012)
    def tell(k):why[k]=why.get(k,0)+1
    goals=[]
    for off in places:
        d=np.array([off[0],off[1],0.]);e=plate['center']-d[:2]
        if not(.26<e[0]<.86 and np.hypot(*e)<.88):continue
        for psi in np.arange(12)*np.pi/6:
            A0=Rot.from_rotvec([0,0,psi]).as_matrix()@A
            for phi in np.arange(8)*np.pi/4:
                s=np.array([np.cos(phi),np.sin(phi),0.]);lip=c+(s@A0)*(o['r']+.008)          # rim point on the pouring side, hand frame
                ax=np.array([-s[1],s[0],0.]);goals.append((off,psi,phi,A0,lip,ax,e-s[:2]*.015,d))
    if not goals:note['tip_why']='plate out of reach';return None
    def turn_cost(g):
        # About the line through the pads the pan can swing freely, and a load that falls on the side of the hand touches it: best is to pour across the handle.
        _,_,phi,A0,_,ax,_,_=g;s=np.array([np.cos(phi),np.sin(phi),0.]);d=A0@c;d=d/max(1e-6,np.linalg.norm(d[:2]));return .20*abs(float(ax@A0[:,0]))+.30*max(0.,-float(s[:2]@d[:2])-.1)
    cost=[np.hypot(g[0][0],g[0][1])+.03*abs((g[1]+np.pi)%(2*np.pi)-np.pi)+turn_cost(g)for g in goals];order=np.argsort(cost,kind='stable');by={}
    for off in dict.fromkeys(goals[i][0]for i in order):
        idx=[i for i in order if goals[i][0]==off];r=plan.Router(P-goals[idx[0]][7],z0,h.q);fl=plate['rim']+.022
        for angle in angles:        # cheap batched test of the end pose, then the whole motion
            G=[]
            for i in idx:g=goals[i];G.append((*lip_way(X,g[3],g[4],g[6],fl,g[5],angle,angle)[-1],.03))
            bad=r.ends(h.q,G)
            for i,w in zip(idx,bad):
                if w:tell(w);continue
                if plan.WORK[0]-t>work:note['tip_why']=why;return None
                off,psi,phi,A0,lip,ax,pivot,d=goals[i];seq=lip_way(X,A0,lip,pivot,fl,ax,angle);a0,B0=seq[0]
                e=r.end(h.q,a0,B0,.03)
                if e:tell('level '+e);continue
                way,w2=r.go(h.q,p,A,a0,B0,.03,load)
                if way is None:tell('route '+(str(w2[-1][2])if w2 else''));continue
                qn=way['q'];ok=True;a,B=a0,B0
                for x,Q in seq[1:]:
                    qn,w3,_,_=r.leg(qn,a,B,x,Q,.03,None)
                    if qn is None:tell('tip '+w3);ok=False;break
                    a,B=x,Q
                if ok:note['tip']=dict(off=off,heading=round(float(psi),2),side=round(float(phi),2),angle=angle,lip=pivot.round(3).tolist());return dict(way=way['way'],seq=seq,off=np.array(off,float),ax=ax,lip=lip,pivot=pivot,angle=angle)
    note['tip_why']=why;return None
def plate_of(S,o,note,b):
    """An empty round dish on the counter, away from the pan."""
    c=[q for q in pan_on(S,{})if abs(q['support']-b)<.005 and .008<q['rim']-b<.046 and-.004<q['floor']-b<.022 and q['r']>.075 and q['handle']is None and np.linalg.norm(q['center']-o['center'])>q['r']+o['r']-.02]
    note['round']=[[*q['center'].round(3).tolist(),round(q['r'],3)]for q in c]
    if c:q=max(c,key=lambda q:q['r']-.05*np.linalg.norm(q['center']-o['center']));return dict(center=q['center'],r=.6*q['r'],floor=q['floor'],rim=q['rim'])
    n={};x=pick.destination(S,dict(destination='plate'),None,n,None);note['plates']=n.get('destinations')
    if x is None and n.get('destinations'):      # several: the one nearest to the pan and off the cooktop
        c=[d for d in n['destinations']if np.linalg.norm(np.array(d[:2])-o['center'])>o['r']+.10 and d[3]<.045]
        if c:d=max(c,key=lambda d:d[2]-.03*np.linalg.norm(np.array(d[:2])-o['center']));x=dict(center=np.array(d[:2]),r=d[2],floor=b+d[3],rim=b+d[4])
    return x if x is not None and np.linalg.norm(x['center']-o['center'])>o['r']+.06 else None
def better(h,old,x):
    if x is None:return old
    w=see.tow(h.s,np.r_[x['center'],0.])[:2];d=np.linalg.norm(w-old['world']);return dict(x,world=w)if d<.13 and x['r']>old['r']-.004 or x['r']>old['r']+.02 else old
def hold_pan(h,v,grab,rep,want_plate):
    """Look, stand, grasp the handle, lift. Returns state with everything the next step needs."""
    S=see.Scene();S.add(v,h.q,'left');h.drive(np.array([-.16,0.]),'step back');pick.seen(S,h,grab,'start');looks=0;grabs=0;rep['tries']=[];plate=None
    while True:
        note={};rep['tries'].append(note);S.rebase(h.s);o=choose_pan(pan_on(S,note));b=note['counter']
        if want_plate and o is not None and plate is None:
            x=plate_of(S,o,note,b)
            if x is not None and x['r']>.030:plate=dict(x,world=see.tow(h.s,np.r_[x['center'],0.])[:2])
        elif want_plate and o is not None:      # a nearer or freer view of the same plate
            x=plate_of(S,o,note,b);plate=better(h,plate,x)
        if o is None or o['handle']is None or(want_plate and plate is None):
            if looks>=5 or not pick.survey(S,h,grab,looks,note,dict(source='counter')):raise Stop('no pan'if o is None else'no handle seen'if o['handle']is None else'no plate')
            looks+=1;continue
        hand=o['center']+o['handle']['u']*(o['r']+.06)
        if not rep.get('stood')and(abs(hand[1])>.36 or hand[0]>.66 or hand[0]<.36):
            q=np.array([np.clip(hand[0]-.50,-.16,0.),np.sign(hand[1])*max(0.,abs(hand[1])-.15)]);rep['stood']=q.round(3).tolist()
            if np.hypot(*q)>.04:h.travel(q,'to the handle');pick.seen(S,h,grab,'front');continue
        if not rep.get('close%d'%grabs):
            rep['close%d'%grabs]=1
            if vessel.hover(S,h,dict(o,pts=o['pts']),hand,grab,note,grabs):continue
        h.settle();P=vessel.rest(S,o);G=grips(o,P,note);best=vessel.reachable(h,o,P,G,sorted(vessel.SIDE,key=lambda a:np.hypot(*a)),note,limit=12,at=hand)if G else None
        if best is None:
            if looks>=5 or not pick.survey(S,h,grab,looks,note,dict(source='counter')):raise Stop('no route to the handle')
            looks+=1;continue
        if np.hypot(*best['off'])>.01:
            h.travel(best['off'],'small shift');pick.seen(S,h,grab,'shift%d'%len(rep['tries']));rep['shifts']=rep.get('shifts',0)+1
            if rep['shifts']>4:raise Stop('base shifts used')
            continue
        g=best['g'];note['grasp']={k:(np.round(g[k],3).tolist()if k=='p'else round(float(g[k]),3))for k in('p','width','yaw','tilt','lever','under','run')};grabs+=1
        ok=vessel.straight(h,best['way']['way'],'approach')
        if ok or h.log[-1]['error_mm']<12:
            h.grip(1,30,'close');held=h.gap();lim=max(.002,.4*held);note['held_mm']=round(1000*held,1);good=held>.0025
            if good:
                p,A=h.pose()
                try:h.follow(p+[0,0,.03],A,'lift',tol=.012,cap=.008,hold=lim);h.follow(p+[0,0,.09],A,'lift',tol=.015,cap=.014,hold=lim)
                except Stop as e:
                    if str(e)!='slipped':raise
                    good=False
            if good:
                L=(o['pts']-g['p'])@best['R'];S2=see.Scene();pick.seen(S2,h,grab,'lift%d'%grabs,hold=(L.min(0),L.max(0)))
                o.update(g=g,Rg=best['R']);return dict(S=S,S2=S2,o=o,g=g,L=vessel.box(dict(o),g,best['R'])[2],lim=lim,held=held,b=b,plate=plate,world=see.tow(h.s,o['pts']))
            note['failed']='not held'
        h.grip(0,12,'reopen');p,A=h.pose();h.follow(p-A[:,2]*.10,A,'back out',tol=.02);p,A=h.pose();h.follow(np.r_[p[:2],max(p[2],1.30)],A,'rise',tol=.03);S=vessel.again(h,grab,'retry%d'%grabs);looks=max(looks,1)
        if grabs>=3:raise Stop('pan not held')
def tip_over(h,st,grab,rep):
    """Carry level, tip with the lip fixed over the plate, shake lightly, come back level."""
    S,o,L,lim=st['S'],st['o'],st['L'],st['lim'];note=rep.setdefault('tipping',{});from scipy.spatial import cKDTree
    def scene():
        S.rebase(h.s);P=S.points()[0];x=see.tob(h.s,st['world']);return P[cKDTree(x).query(P,distance_upper_bound=.012)[0]>.011]
    best=None;F=[a for a in vessel.SIDE if abs(a[1])<=.73]
    for k in range(6):
        pl=dict(st['plate'],center=see.tob(h.s,np.r_[st['plate']['world'],0.])[:2]);p,A=h.pose();h.settle()
        best=tip_plan(h,scene(),L,o,A,p,pl,note,[(0.,0.)]if k==0 else F if k==1 else[(0.,0.),(0.,.05),(0.,-.05),(-.05,0.),*F])
        if best is not None and np.hypot(*best['off'])<.012:break
        if k==0:vessel.shelter(h,scene(),L,st['b']+.20,lim,note);continue
        if best is None:raise Stop('no way to tip over the plate')
        off=best['off'];off=off+[0.,.05*np.sign(off[1])]if abs(off[1])>.01 else off;note.setdefault('offs',[]).append(np.round(off,3).tolist())      # the first place that just works is at the edge of the reach: a little further
        vessel.travel_held(h,off,lim)
        if k<5:      # the plate is near now: measure it again before the load goes down
            S.rebase(h.s);pick.seen(S,h,grab,'plate%d'%k,hold=(L.min(0),L.max(0)));n4=note.setdefault('plate%d'%k,{});c=see.tob(h.s,np.r_[st['center_world'],0.])[:2];x=plate_of(S,dict(o,center=c),n4,st['b']);p0=st['plate'];st['plate']=better(h,p0,x);note.setdefault('plate_moved',[]).append(round(float(np.linalg.norm(st['plate']['world']-p0['world'])),3))
    if best is None or np.hypot(*best['off'])>.012:raise Stop('no way to tip over the plate')
    vessel.straight(h,best['way'],'carry level',.008,lim,.024);seq=best['seq']
    for x,Q in seq[1:]:h.follow(x,Q,'tip',tol=.02,rot=.10,cap=.02,hold=lim,slack=6)
    x,Q=seq[-1]
    for k in range(3):       # a load that sticks gets a small shake along the pouring line
        for dz in(.018,0.):h.follow(x+[0,0,dz],Q,'shake',tol=.008,rot=.12,cap=.03,hold=lim,slack=4)
    for _ in range(6):h.tick(np.zeros(3),np.zeros(3),'wait',None)
    x,Q=seq[-1];h.follow(x+[0,0,.10],Q,'rise tipped',tol=.02,rot=.12,cap=.025,hold=lim,slack=6)      # first up and off the load, then level
    for x,Q in seq[-2::-1]:h.follow(x+[0,0,.10],Q,'level again',tol=.02,rot=.10,cap=.025,hold=lim,slack=6)
    return best
def back(h,st,grab,rep,b):
    """To the place and height where the pan stood."""
    o=st['o'];X=st['world'];m=(X[:,:2].min(0)+X[:,:2].max(0))/2;S=st['S'];S.rebase(h.s)
    x=see.tob(h.s,X);mid=(x[:,:2].min(0)+x[:,:2].max(0))/2;top=o['support'];c0=see.tow(h.s,np.r_[mid,0.])[:2]
    # The middle of the bounding box depends on the heading, so the target is given for the disc centre and corrected per heading in level_disc.
    return level_disc(h,st,top,rep)
def level_disc(h,st,top,rep,spots=None,stage='return'):
    """Like vessel.set_down, but it is the disc centre that has to come to the target."""
    o,L=st['o'],st['L'];c=((np.r_[o['center'],o['rim']]-o['g']['p'])@o['Rg']);D=dict(st);save=vessel.level_put
    def put(h_,P,L_,places,targets,note,work=9000):
        p,A=h_.pose();t=plan.WORK[0];z0=h_.s['base'][2];load=vessel.level(L_,A);why={}
        for off in places:
            d=np.array([off[0],off[1],0.]);r=None
            for xy,z in targets:
                e=xy-d[:2]
                if not(.24<e[0]<.86 and np.hypot(*e)<.90):continue
                r=r or plan.Router(P-d,z0,h_.q)
                for dy in(0,.3,-.3,.6,-.6,.9,-.9,1.3,-1.3,1.8,-1.8,2.4,-2.4,3.1):
                    if plan.WORK[0]-t>work:note['no_put']=why;return None
                    R1=Rot.from_rotvec([0,0,dy]).as_matrix()@A;under=-float((L_@R1.T)[:,2].min());p1=np.r_[e-(R1@c)[:2],z+under+.010];bad=r.end(h_.q,p1,R1,.03)
                    if bad:why[bad]=why.get(bad,0)+1;continue
                    way,w=r.go(h_.q,p,A,p1,R1,.03,load)
                    if way is None:why[str(w[-1][2])if w else'?']=why.get(str(w[-1][2])if w else'?',0)+1;continue
                    return dict(way=way,p=p1,R=R1,off=np.array(off,float),xy=np.array(xy),turn=dy)
        note['no_put']=why;return None
    vessel.level_put=put
    try:
        if spots is None:
            q=np.median(st['world'],0);center=st['center_world'];spots=[(center,top)]
        return vessel.set_down(h,D,spots,rep,None,st['b'],stage)
    finally:vessel.level_put=save
def basin_spots(S,o,b,note):
    """Places in the basin where the disc is clear of the walls, deepest clearance first."""
    HB,UB,_=S.bev(b-.012);r=see.recess(HB,UB,b,'sink',see.front(S.bev(b+.40)[0],b))
    if not r:return[]
    r=max(r,key=lambda x:x['area']);D=nd.distance_transform_edt(np.pad(r['region'],1))[1:-1,1:-1]*see.CELL;i=np.argwhere(D>max(.05,.80*o['r']));v=D[tuple(i.T)];o_=np.argsort(-v);out=[]
    for k in o_:
        x=see.xy(*i[k])
        if all(np.linalg.norm(x-a[0])>.045 for a in out):out.append((x,r['floor']))
        if len(out)>=6:break
    note['basin']=[[*x.round(3).tolist(),round(z-b,3)]for x,z in out];return out
# ---------- sentences ----------
def kind(text):
    s=vessel.steps(text)
    if not s:return None
    if s[0]['do']=='act'and s[0]['verb']=='dump'and s[0].get('tool')=='pan'and'plate'in s[0]['item']and len(s)>1 and s[1]['do']=='move'and s[1]['item']=='pan'and s[1]['dst']in('stove','burner'):return'tip'
    if s[0]['do']=='move'and s[0]['item']=='pan'and s[0]['dst']=='sink'and s[0]['src']in(None,'counter'):return'sink'
def accepts(text):return kind(text)is not None
def run(text,v,send,grab,budget,judge=None):
    k=kind(text);log=[];rep=dict(text=text,steps=[],log=log,kind=k);n=[0]
    if k is None:return dict(rep,reason='not routed')
    h=pick.Hand(v,send,budget,log)
    def g(name,camera='left'):n[0]+=1;return grab('s%d_%s'%(n[0],name),camera=camera)
    try:
        st=hold_pan(h,v,g,rep,k=='tip');st['center_world']=see.tow(h.s,np.r_[st['o']['center'],0.])[:2]
        if k=='tip':
            tip_over(h,st,g,rep);g('tipped','left');g('tipped','right');back(h,st,g,rep,st['b']);pr=h.pose()[0];vessel.let_go(h,st['g']);rep['away']=vessel.away(h,[np.r_[st['center_world'],st['o']['support']],see.tow(h.s,pr)]);rep['reason']='pan returned'
        else:
            S=st['S'];S.rebase(h.s);s=basin_spots(S,st['o'],st['b'],rep)
            if not s:raise Stop('no basin')
            level_disc(h,st,None,rep,[(see.tow(h.s,np.r_[x,0.])[:2],z)for x,z in s],'sink');pr=h.pose()[0];vessel.let_go(h,st['g']);rep['away']=vessel.away(h,[see.tow(h.s,pr)]);rep['reason']='pan in the basin'
        g('after','left');g('after','right')
    except Stop as e:
        rep['reason']=str(e)
        try:g('end','left');g('end','right')
        except Exception:pass
    except Done:rep['reason']='native end'
    rep['used']=h.n;return rep
