"""Take one named thing out of an open cabinet, stand it upright on the kitchen scale, close the cabinet.
The way out of the cabinet and the release belong to enclose.py (casa_enclose); new here are the scale as a destination and the doors.
A scale is a small level platform on the counter, higher than a mat and smaller than a cutting board, with nothing on it."""
import re
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Rot
import see,pick,arm
from pick import Hand,Stop,Done
def parse(text):
    t=' '.join(re.sub(r'[^a-z ]+',' ',text.casefold()).split())
    m=re.fullmatch(r'(?:please )?(?:pick|take|get|grab) (?:up )?(?:the |a )?([a-z ]+?) (?:from (?:the )?(?:cabinet|cupboard) )?and (?:place|put) it on (?:the |a )?(?:digital |kitchen )?scale(?: for weighing)?(?: (?:and|then|and then) close (?:the )?(?:cabinet|cupboard)(?: doors?)?)?',t)
    return m[1]if m else None
def accepts(text):return parse(text)is not None
def scales(S,note=None,small=False):
    """Level small platforms on the counter, best first: centre, free radius and height."""
    P,C,U=S.points();b=see.counter(P,U)
    if b is None:return[]
    H,U2,_=S.bev(b+.40);out=[];ok=np.isfinite(H)&(U2>.95)&(H>b+.012)&(H<b+.095)
    for z in np.arange(b+.016,b+.094,.003):
        lab,n=nd.label(nd.binary_closing(np.pad(ok&(abs(H-z)<.004),6),iterations=3)[6:-6,6:-6])
        for t,sl in enumerate(nd.find_objects(lab),1):
            m=np.pad(lab[sl]==t,3);m=nd.binary_fill_holes(m);A=m.sum()*see.CELL**2
            if not(.0022 if small else .0055)<A<.075:continue
            q=see.xy(*np.nonzero(m));c=q-q.mean(0);w,V=np.linalg.eigh(np.cov(c.T));e=np.ptp(c@V,axis=0)+see.CELL
            if e.min()<(.055 if small else .078)or e.max()>.36 or e.max()/e.min()>1.9 or A/e.prod()<(.44 if small else .62):continue
            g=np.zeros(H.shape,bool);i,j=np.nonzero(m);i=i+sl[0].start-3;j=j+sl[1].start-3;k=(i>=0)&(i<see.NX)&(j>=0)&(j<see.NY);g[i[k],j[k]]=True
            ring=nd.binary_dilation(g,iterations=5)&~nd.binary_dilation(g,iterations=2)&np.isfinite(H);top=nd.binary_erosion(g,iterations=2)&np.isfinite(H)
            if small and(ring.sum()<20 or z<b+.03 or np.median(H[ring])<b+.018):continue       # a small or three-sided plate counts only on top of a wider body
            if ring.sum()<20 or top.sum()<20 or(H[ring]>z+.006).mean()>.30 or(H[top]>z+.012).mean()>.10:continue        # a rim, a wall or something on it
            d=nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]*see.CELL;mid=q.mean(0)+[see.CELL*(sl[0].start-3),see.CELL*(sl[1].start-3)]
            out.append(dict(center=mid,r=float(d.max()),floor=float(np.median(H[top])),rim=float(z),area=float(A),sides=e.round(3).tolist(),n=int(ring.sum())))
    if not out and not small:return scales(S,note,True)
    keep=[]
    for x in sorted(out,key=lambda x:(-round(x['floor'],2)if small else 0,-x['area'])):
        if all(np.linalg.norm(x['center']-y['center'])>.07 for y in keep):keep.append(x)
    keep.sort(key=lambda x:abs(np.sqrt(x['area'])-.13)+(.05 if x['floor']-b<.014 else 0.))
    if small:keep.sort(key=lambda x:-x['floor'])
    for x in keep:a=np.linspace(0,2*np.pi,24,endpoint=False);x['pts']=np.c_[x['center'][0]+.7*x['r']*np.cos(a),x['center'][1]+.7*x['r']*np.sin(a),np.full(24,x['floor'])]
    if note is not None:note['scales']=[[*x['center'].round(3).tolist(),round(x['floor']-b,3),x['sides']]for x in keep]
    return keep
_plain=pick.destination
_seen=[]
def destination(S,leg,ground,note,src=None):
    if leg.get('destination')!='scale':return _plain(S,leg,ground,note,src)
    if not _seen:k=scales(S,note);return k[0]if k else None
    x=dict(_seen[1]);w=see.tob(S.ref,_seen[0]);x['center']=w[:2];a=np.linspace(0,2*np.pi,24,endpoint=False);x['pts']=np.c_[w[0]+.7*x['r']*np.cos(a),w[1]+.7*x['r']*np.sin(a),np.full(24,x['floor'])]
    if note is not None:note['scale_remembered']=w.round(3).tolist()
    return x                                    # measured with free sight before the grasp; the thing in the hand and the arm hide parts of it now, and it does not move
def run(text,v,send,grab,budget,judge=None):
    item=parse(text)
    if item is None:return dict(reason='unsupported instruction')
    import enclose,door
    pick.destination=destination;log=[];rep=dict(text=text,log=log);h=Hand(v,send,budget,log)
    try:
        S=see.Scene();S.add(v,h.q);S.add(grab('w0_right',camera='right'),h.q);n0={};sh,_d=door.find(S,n0);known=(dict(v),sh)if sh else None;base,yaw=see.tow(h.s,np.zeros(3)),h.yaw();rep['cabinet']=n0;_seen.clear();k=scales(S,n0)
        if k:_seen.extend((see.tow(S.ref,np.r_[k[0]['center'],k[0]['floor']]),k[0]))
        p,R=h.pose();first=(p,R);h.follow(p+[-.03,0,.02],R,'ready',tol=.012,rot=.1)          # moves at once; the model reads its pictures afterwards
        v=grab('w1_left',camera='left')
        r=enclose.transfer(dict(item=item,source='cabinet',destination='scale',relation='on',_done_in=[]),h,v,grab,judge);rep['transfer']={k:r[k]for k in r if k!='log'};rep['reason']=r['reason']
        if r['reason']=='placed':h.close=0.;h.turn(yaw,'turn home');h.travel(see.tob(h.s,base)[:2],'base home');p,R=h.pose();h.follow(np.r_[max(.26,min(.32,p[0])),p[1],min(1.2,max(p[2],1.08))],R,'clear',tol=.03,rot=.2);door.go_home(h,(first[0]+[-.02,0,.0],first[1]));rep['reason']='placed; '+door.Closer(h,grab,rep).close_all(known=known,inside=r.get('took'))
    except Done:rep['reason']='native end'
    except Stop as e:rep['reason']='stopped: '+str(e)
    rep['steps_used']=h.n;return rep
