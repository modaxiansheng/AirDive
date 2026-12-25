"""Mug from an open cabinet, under the spout of the coffee machine, then the start button.
The tray is the lowest level surface that belongs to the machine, in front of its body and under its overhanging head; the mug goes to the middle of the
machine's width, a hand's breadth behind the front edge of the tray."""
import re
import numpy as np
from scipy import ndimage as nd
import see,pick,coffee
from pick import Hand,Stop,Done
def parse(text):
    t=' '.join(re.sub(r'[^a-z ]+',' ',text.casefold()).split())
    m=re.fullmatch(r'(?:please )?(?:pick|take|get|grab) (?:up )?(?:the |a )?([a-z ]+?) from (?:the )?(?:cabinet|cupboard) (?:and )?(?:place|put) it under (?:the )?coffee (?:machine|maker)(?: dispenser| spout)? (?:and )?(?:then )?(?:press|push) (?:the )?(?:start|power|brew) button',t)
    return m[1]if m else None
def accepts(text):return parse(text)is not None
def tray(S,m):
    """Place for the mug: centre, free radius, floor height; None when no tray is seen."""
    P,C,U=S.points();b=m['base'];k=(P[:,1]>m['y0']-.02)&(P[:,1]<m['y1']+.02)&(P[:,0]>m['front']-.20)&(P[:,0]<m['front']+.22)&(P[:,2]>b+.006)&(P[:,2]<b+.13);Q=P[k];u=U[k]>.93
    if u.sum()<25:return None
    h,e=np.histogram(Q[u,2],np.arange(b+.006,b+.134,.004));h=nd.uniform_filter1d(h.astype(float),3);best=None
    for t in np.argsort(-h)[:6]:
        z=e[t]+.002;q=Q[u&(abs(Q[:,2]-z)<.006)]
        if len(q)<20:continue
        x0,x1=np.quantile(q[:,0],[.03,.97]);y0,y1=np.quantile(q[:,1],[.03,.97])
        if x1-x0<.035 or y1-y0<.05 or y1-y0>.36:continue
        s=len(q)*(1.-.5*min(1.,abs((y0+y1)/2-m['c'][1])/.08))
        if best is None or s>best[0]:best=(s,float(np.median(q[:,2])),x0,x1,y0,y1)
    if best is None:return None
    _,z,x0,x1,y0,y1=best;return dict(z=z,x0=float(x0),x1=float(x1),y0=float(y0),y1=float(y1))
_seen=[]
def place(S,note):
    """The likeliest machine with a tray, as a place for the ordinary release planner."""
    for m in coffee.machines(S,note)[:4]:
        t=tray(S,m)
        if t is None:continue
        c=np.array([t['x0']+min(.058,.55*(t['x1']-t['x0'])+.01),(t['y0']+t['y1'])/2]);a=np.linspace(0,2*np.pi,24,endpoint=False);note['tray']={k:round(v,3)for k,v in t.items()}
        return dict(center=c,r=.03,floor=t['z'],rim=t['z'],under=True,pts=np.c_[c[0]+.02*np.cos(a),c[1]+.02*np.sin(a),np.full(24,t['z'])])
    return None
_plain=pick.destination
def destination(S,leg,ground,note,src=None):
    if leg.get('destination')!='dispenser':return _plain(S,leg,ground,note,src)
    k=place(S,note)if not _seen else None
    if _seen:                                        # measured before the grasp with free sight; the machine does not move
        w=see.tob(S.ref,_seen[0]);k=dict(_seen[1],center=w[:2]);a=np.linspace(0,2*np.pi,24,endpoint=False);k['pts']=np.c_[w[0]+.02*np.cos(a),w[1]+.02*np.sin(a),np.full(24,k['floor'])]
    return k
def run(text,v,send,grab,budget,judge=None):
    item=parse(text)
    if item is None:return dict(reason='unsupported instruction')
    import enclose
    pick.destination=destination;log=[];rep=dict(text=text,log=log);h=Hand(v,send,budget,log);_seen.clear()
    try:
        S=see.Scene();S.add(v,h.q);S.add(grab('b0_right',camera='right'),h.q);n0=rep['machine']={};k=place(S,n0)
        if k is not None:_seen.extend((see.tow(S.ref,np.r_[k['center'],k['floor']]),k))
        p,R=h.pose();first=(p,R);h.follow(p+[-.03,0,.02],R,'ready',tol=.012,rot=.1);v=grab('b1_left',camera='left');base,yaw=see.tow(h.s,np.zeros(3)),h.yaw()
        r=enclose.transfer(dict(item=item,source='cabinet',destination='dispenser',relation='on',_done_in=[]),h,v,grab,judge);rep['transfer']={k:r[k]for k in r if k!='log'};rep['reason']=r['reason'];h.close=0.
        s=coffee.Press(text,v,send,grab,budget);s.h=h;s.v=None;s.log=log;s.ahead=see.tow(h.s,np.array([1.,0,0]))-see.tow(h.s,np.zeros(3));p,R=h.pose()
        h.follow(np.r_[max(.26,min(.30,p[0])),p[1],max(p[2],1.12)],R,'clear',tol=.03,rot=.2);h.follow(first[0]+[-.02,0,.03],first[1],'home',tol=.03,rot=.2);h.settle()
        rep['reason']=r['reason']+'; '+s.press_all(judge);rep['press']={k:x for k,x in s.rep.items()if k!='log'}
    except Done:rep['reason']='native end'
    except Stop as e:rep['reason']='stopped: '+str(e)
    rep['steps_used']=h.n;return rep
