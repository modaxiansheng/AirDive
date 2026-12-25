"""Packages by metric shape first, colour second. Depth steps cut touching items apart."""
import numpy as np,cv2
from airdive_v3 import fixtures
import depthvis as D
def items(obs,minimum=40):
    xyz,rgb=fixtures._scene(obs);z=xyz[...,2]
    m=np.isfinite(z)&(z>.007)&(z<.20)&(abs(xyz[...,0])<.42)&(abs(xyz[...,1])<.46)
    cut=np.zeros_like(m)
    for ax in(0,1):
        g=np.linalg.norm(np.diff(np.nan_to_num(xyz,nan=9.),axis=ax),axis=-1)>.018
        a=[slice(None)]*2;b=[slice(None)]*2;a[ax]=slice(1,None);b[ax]=slice(None,-1);cut[tuple(a)]|=g;cut[tuple(b)]|=g
    n,lab,st,_=cv2.connectedComponentsWithStats((m&~cut).astype(np.uint8),connectivity=4)
    for k in range(1,n):
        if st[k,4]<minimum:continue
        q=lab==k;p=xyz[q];h=float(np.quantile(p[:,2],.985))
        rect=cv2.minAreaRect(p[:,:2].astype(np.float32));a,b=sorted(rect[1])
        if b>.30 or h<.012:continue
        cap=p[p[:,2]>h-.006];lo,hi=np.quantile(cap[:,:2],[.02,.98],axis=0);flo,fhi=np.quantile(p[:,:2],[.01,.99],axis=0)
        c=rgb[:,q].T;med=np.median(c,axis=0);sat=np.median((c.max(1)-c.min(1))/(c.max(1)+1))
        top=rgb[:,q&(z>h-.008)].T;tm=np.median(top,axis=0)
        yield dict(cap_mid=(lo+hi)/2,h=h,short=float(a),long=float(b),xy=(lo+hi)/2,cap=hi-lo,foot=fhi-flo,mid=(flo+fhi)/2,n=int(st[k,4]),rgb=med,top=tm,sat=float(sat))
GROUPS=(((.0125,.0235),('cream cheese','butter')),((.0235,.036),('chocolate pudding',)),((.068,.092),('alphabet soup','tomato sauce')),
        ((.104,.122),('bbq sauce',)),((.127,.1405),('milk','orange juice')),((.1405,.157),('ketchup','salad dressing')))
SHAPE={'cream cheese':((.030,.046),(.062,.086)),'butter':((.028,.044),(.055,.084)),'chocolate pudding':((.034,.052),(.058,.086)),
       'alphabet soup':((.045,.070),(.050,.074)),'tomato sauce':((.045,.070),(.050,.074)),'bbq sauce':((.010,.045),(.022,.060)),
       'milk':((.018,.060),(.040,.070)),'orange juice':((.018,.060),(.040,.070)),'ketchup':((.008,.050),(.028,.075)),'salad dressing':((.012,.055),(.034,.075))}
def lean(name,c):
    """Signed colour evidence, positive for the first name of the pair."""
    r,g,b=c['rgb']/max(1.,c['rgb'].sum());tr,tg,tb=c['top']/max(1.,c['top'].sum())
    pair=next(p for _,p in GROUPS if name in p)
    if len(pair)==1:return 1.
    v=dict(zip((('cream cheese','butter'),('alphabet soup','tomato sauce'),('milk','orange juice'),('ketchup','salad dressing')),
               ((b-r)+.12,(b-r)+.02,b-.175,max(-1,min((r-g)-.09,.40-tg)))))[pair]
    return float(v if name==pair[0]else -v)
def basket(obs):
    c=[p for p in items(obs,120)if .125<p['h']<.17 and p['long']>.13 and p['short']>.10]
    return dict(name='basket',xy=c[0]['mid'],size=c[0]['foot'],height=c[0]['h'])if len(c)==1 else None
CENTRE=(.0185,.028,.078,.112,.1355,.146)
def lifted(every):
    """Some tables draw their items slightly above the measured surface. One common offset for the whole table."""
    best=(0,0.)
    for off in np.arange(0.,.0165,.0015):
        n=sum(min(abs(p['h']-off-c)for c in CENTRE)<.0026 for p in every if p['long']<.10)
        if n>best[0]+(off>0):best=(n,float(off))
    return best[1]
def find(obs,goals):
    """Locate every goal. Shape class first. Two items of one class are told apart by comparing them with each other;
    a single one is taken as the item the instruction speaks about."""
    got={};every=list(items(obs));off=lifted(every);used=[]
    for name in goals:
        (lo,hi),pair=next(x for x in GROUPS if name in x[1]);(a,b),(c,d)=SHAPE[name]
        c_=[p for p in every if lo<p['h']-off<hi and a<p['short']<b and c<p['long']<d and not any(p is q for q in used)]
        if not c_:continue
        c_.sort(key=lambda p:-lean(name,p))
        if len(c_)>1 and lean(name,c_[0])-lean(name,c_[1])<.012:continue
        p=c_[0];used.append(p);tall=p['h']>.06
        got[name]=dict(name=name,xy=p['cap_mid']if tall else p['mid'],size=np.maximum(p['foot'],p['cap'])if tall else p['foot'],height=p['h'])
    return got
def load(obs,servo,goals,carry,fallback_basket=None):
    """The 543 loading loop on these detections."""
    view=servo.env.observe();found=find(view,goals)
    # The first frame is unobstructed for items the parked arm now hides, and the other way round.
    first=find(obs,goals)
    for n in goals:
        if n not in found and n in first:found[n]=first[n]
    box=basket(view)or basket(obs)or fallback_basket
    if box is None or any(n not in found for n in goals):return False
    cans=set(goals)<={'alphabet soup','tomato sauce'}
    for i,name in enumerate(goals):
        offset=np.array([0.,(i-(len(goals)-1)/2)*.066])
        if cans:offset=np.array([.034*(len(goals)-1-2*i),0.])
        for attempt in range(2):
            if servo.done:return True
            if carry(servo,found[name],box,obs.table_z,offset,attempt,list(found.values())):break
            if servo.done:return True
            again=find(servo.env.observe(),[name])
            if name not in again:return True
            found[name]=again[name]
    return True
