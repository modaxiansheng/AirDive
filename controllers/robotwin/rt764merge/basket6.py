"""One small thing into a basket with a rail, then the other hand lifts the basket: select(text), rollout(...). Same interface as lid.py.

The basket is a tall hollow body whose top is a narrow rail. Each half between rail and wall is measured. The thing goes into a half that the hand
can enter without touching the seen rail or walls, and the hand opens only as far as it must in there. Then this hand leaves and the other one
takes the rail. One wrist attitude per hand, found in the arm model before the first motion."""
import re
import numpy as np
import cv2
import contact5 as c
import seen6 as s
from reach.kin import attitude
need=c.need;PlanningError=c.PlanningError
OVER=('can:basket','object:basket')          # the base routes this skill replaces. Leave ('object:basket',) to keep the base can route.
SIZE=dict(can=(.055,.058,.105),car=(.042,.080,.034),box=(.063,.090,.026))
def noun(text):
    t=c.words(text);head=t.split('basket')[0]
    if re.search(r'\b(?:toy ?car|car|vehicle)\b',head):return'car'
    if re.search(r'\b(?:playing ?cards?|playingcards|cards?|deck)\b',head):return'box'
    if re.search(r'\b(?:drinks?|soda|cola|beverage) container\b',head):return'can'
    if re.search(r'\b(?:can|tin)\b',head):return'can'
    return'box'if re.search(r'\bbox\b',head)else None
def select(text):
    import route
    t=c.words(text)
    if'object:basket'in OVER and noun(text)and re.search(r'^pick and move the .* then (?:shift|move|lift) the .*\bbasket\b',t):return True
    try:return route.kind(text)in OVER and noun(text)is not None
    except PlanningError:return False
class Basket:pass
def find(obs,cloud,good,parts):
    out=[]
    for b in parts:
        a,l=b.size
        if not(.10<b.height<.24 and .11<a<.24 and .14<l<.32):continue
        top=b.points[b.points[:,2]>obs.table_z+b.height-.013,:2]
        if len(top)<60:continue
        m=np.median(top,0);t=np.linalg.eigh(np.cov(top.T))[1][:,1];t=t if t[0]>0 else-t;n=np.array([-t[1],t[0]]);along,cross=(top-m)@t,(top-m)@n
        L=np.quantile(along,[.02,.98]);W=np.quantile(cross,[.03,.97])
        if not .06<np.ptp(L)<.22 or np.ptp(W)>.042 or np.ptp(W)>.45*np.ptp(L):continue
        o=Basket();o.rail=m+t*L.mean()+n*W.mean();o.t,o.n=t,n;o.half=np.ptp(W)/2;o.top=obs.table_z+b.height;o.body=b
        # Every point over the footprint belongs to the basket: its floor and front are other bodies in the depth image.
        rel=cloud[...,:2]-o.rail;x,y=rel@t,rel@n;wall=b.points[(b.points[:,2]>obs.table_z+.35*b.height)&(b.points[:,2]<obs.table_z+.85*b.height),:2]-o.rail
        u,v=wall@t,wall@n
        if len(wall)<60:continue
        o.x=np.quantile(u,[.01,.99])
        near=(abs(x-o.x.mean())<np.ptp(o.x)/2+.02)&good&(cloud[...,2]>obs.table_z+.02);side=[]
        o.y=np.quantile(v,[.01,.99])
        # A half that the picture shows only through the opening: its outer wall is the farthest rise within 0.16 m of the rail.
        lo=y[near&(y<-.03)&(y>-.16)&(cloud[...,2]>obs.table_z+.4*b.height)];hi=y[near&(y>.03)&(y<.16)&(cloud[...,2]>obs.table_z+.4*b.height)]
        reach=max(-o.y[0],o.y[1])
        o.y=np.array([min(o.y[0],lo.min()if len(lo)>20 else 0),o.y[1]])
        if min(-o.y[0],o.y[1])<.05:continue
        o.mask=(abs(x-o.x.mean())<np.ptp(o.x)/2+.012)&(y>o.y[0]-.02)&(y<o.y[1]+.02)&good&(cloud[...,2]>obs.table_z+.003);out.append(o)
    need(len(out)==1,'no single basket with a rail: '+str(len(out)));return out[0]
def things(obs,parts,kind,o,box,text):
    from scripts import twin_eval as twin
    import canpot
    S=np.array(SIZE[kind]);out=[]
    for b in parts:
        if b.edge and(kind=='can'or b.size[1]<.7*S[1]or b.size[0]<.8*S[0])or np.any(o.mask&b.mask)or b.height>.16 or b.size[0]>.084 or b.size[0]<.018 or b.size[1]>.16 or b.height<.012:continue
        m=np.r_[b.size,b.height];fit=-float(abs(np.log(m/S))@[1,1,.8])
        if fit<-1.6:continue
        out.append((fit+1.5*(twin.overlap(box,b.box)if box else 0)+.5*(canpot.tint(obs,b,text)-1)-.2*b.edge,b))
    need(out,'the thing to pick is not seen');out.sort(key=lambda v:-v[0]);return[b for f,b in out if f>out[0][0]-.35][:3]
def grips(b,kind,table_z):
    """(yaw, gap) of grips whose jaw line crosses the short side; every direction for a round can."""
    w=float(b.size[0])
    if kind=='can':return[(k*np.pi/12,w)for k in range(24)]
    # yaw is the direction of the long side; both half turns, small deviations never.
    out=[(b.yaw,w),(b.yaw+np.pi,w)]
    if b.size[1]<.075:out+=[(b.yaw+np.pi/2,float(b.size[1])),(b.yaw-np.pi/2,float(b.size[1]))]
    return out
def under(rest,a,z,b,turn):
    """Scene points below the thing on its straight way from a to z while it turns, with 8 mm around it."""
    lo,hi=np.minimum(a,z)-.09,np.maximum(a,z)+.09;p=rest[((rest[:,:2]>lo)&(rest[:,:2]<hi)).all(1)];hit=np.zeros(len(p),bool)
    for f in np.linspace(0,1,9):
        v=p[:,:2]-a-f*(z-a);y=b.yaw+turn*f;hit|=(abs(v@[np.cos(y),np.sin(y)])<b.size[1]/2+.008)&(abs(v@[-np.sin(y),np.cos(y)])<b.size[0]/2+.008)
    return p[hit]
def plan_put(obs,move,cloud,good,b,kind,o,hand,detail):
    z0=obs.table_z;p=cloud[good];rest=cloud[good&~b.mask];rest=rest[rest[:,2]>z0+.010];bin_=cloud[o.mask];h=b.height
    if kind=='can':pinch=min(.62*h,h-.028);xy=b.xy
    else:pinch=max(.010,min(.5*h,h-.010));xy=b.xy
    mine=s.tree(rest,xy);inside=s.tree(bin_,o.rail);start=move.state(hand)[:2];near=np.sign((xy-o.rail)@o.n)or 1.
    # A long thing may be turned on the way, so that it fits between rail and wall. A round one never needs that.
    turns=(0.,)if kind=='can'else[t*np.pi/12 for t in(0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6)]
    r=float(np.hypot(*b.size)/2 if kind!='can'else b.size[1]/2);wide=lambda q:c.body(min(.09,q[3]+q[8]));out90=c.body(.09)
    def ways(q):
        y,l,a,g,k,low,u,e,more=q;rot=attitude(y,l,a);laid=attitude(y+u,l,a+u);edge=o.y[1]if k>0 else-o.y[0];mid=(o.half+edge)/2
        # As near to the rail as the thing allows, so that it rests in the middle of the basket.
        turn=abs(np.cos(b.yaw+u-np.arctan2(*o.n[::-1])));across=(b.size[1]*turn+b.size[0]*np.sqrt(max(0,1-turn**2)))/2 if kind!='can'else r
        # Clear of the rail, and inside the outer wall; from above the wall it may cover the brim by 4 mm, it then slides in.
        if mid+e-across<o.half+.002 or mid+e+across>edge+(.004 if low>.11 else-.003):return None
        spot=o.rail+o.t*o.x.mean()+o.n*k*(mid+e);                # e: a little away from the rail, room for the jaw on that side
        lane=under(rest,xy,spot,b,u);high=max(z0+.06,float(np.quantile(lane[:,2],.998))if len(lane)else 0)+pinch+.015
        grip=np.r_[xy,z0+pinch];put=np.r_[spot,z0+low+pinch]
        return[('approach',np.r_[xy,z0+max(.10,h+.05)],rot),('lower',grip,rot),('lift',np.r_[xy,high],rot),('transport',np.r_[spot,high],laid),('place',put,laid),('retract',np.r_[spot,high+.02],laid)]
    pick=lambda q,w:c.clear(np.linspace(w[0][1],w[1][1],4),np.repeat(w[0][2][None],4,0),out90,mine,.003)
    drop=lambda q,w:c.clear(np.linspace(w[3][1],w[4][1],5),np.repeat(w[3][2][None],5,0),wide(q),inside,.001)
    got=None
    for l in(0.,.2,.35,.5,.65):
        got=got or s.serve(hand,z0,[(y,l,y,g,k,low,u,e,more)for low in(.05,.08,.115)for e,more in(((0.,.022),)if kind=='can'else((0.,.022),(.007,.022),(.007,.012),(.012,.012)))for u in turns for k in(near,-near)for y,g in grips(b,kind,z0)],ways,start,(pick,drop),limit=8)
    if not got:detail['why']='no attitude serves pick, carry and drop';return None
    detail.update(yaw=float(got[0][0]),lean=got[0][1],half=float(got[0][4]),low=got[0][5],gap=got[0][3],turn=float(got[0][6]),more=got[0][8]);return got
def plan_raise(obs,move,cloud,o,hand,detail):
    z=o.top-.012;P=cloud[o.mask];rel=P[:,:2]-o.rail;P=P[(abs(rel@o.n)>o.half+.012)|(P[:,2]<o.top-.045)];around=s.tree(P,o.rail);yaw=float(np.arctan2(o.t[1],o.t[0]));options=[(y,l,y,q,up)for l in(0.,.2,.35,.5,.65)for up in(.10,.06)for q in(0.,.02,-.02)for y in(yaw,yaw+np.pi)]
    def ways(v):
        y,l,a,q,up=v;rot=attitude(y,l,a);x=o.rail+o.t*q
        return[('basket approach',np.r_[x,z+.057],rot),('lower',np.r_[x,z],rot),('basket lift',np.r_[x,z+up],rot)]
    room=lambda v,w:c.clear(np.linspace(w[0][1],w[1][1],4),np.repeat(w[0][2][None],4,0),c.body(.09),around,.002)
    got=s.serve(hand,obs.table_z,options,ways,move.state(hand)[:2],(room,),limit=8)
    if got:detail['raise']=dict(yaw=float(got[0][0]),lean=got[0][1],shift=got[0][3],up=got[0][4])
    return got
def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    text=c.words(obs.instruction);kind=noun(obs.instruction)
    def lift(move,frame,cloud,o,other,d):
        got=plan_raise(frame,move,cloud,o,other,d);need(got,'the other hand cannot reach the rail');way={k:(p,r)for k,p,r in got[1]}
        move.go(other,*way['basket approach'],1.,'basket approach');move.go(other,*way['lower'],1.,'lower',tolerance=.006,allow=.012)
        width=move.go(other,*way['lower'],0.,'grasp',dwell=3)
        if move.done:return True
        if width is None or width<.12:move.go(other,*way['basket approach'],1.,'withdraw',allow=.05);raise PlanningError('the rail was not between the jaws')
        move.go(other,*way['basket lift'],0.,'basket lift',allow=.05)
        if not move.done:                                            # outwards, to the side of the hand that holds it
            x,r,_=move.state(other);move.go(other,x+np.r_[.05*(1 if other=='right'else-1),0,0],r,0.,'carry',allow=.2)
        return True
    def run(move,detail,plans):
        detail['looks']=[];frame=obs;put=None;home={h:move.state(h)[:2]for h in c.HANDS}
        for look in range(3):
            if look:frame=env.observe()
            if save_frame and look<2:save_frame(look,frame)
            d={};detail['looks'].append(d)
            try:
                cloud,good,parts=s.scene(frame);o=find(frame,cloud,good,parts);d['basket']=dict(rail=o.rail.round(4).tolist(),x=o.x.round(3).tolist(),y=o.y.round(3).tolist(),top=round(o.top-frame.table_z,3))
                if put is None:
                    # The answer to the first question is reused: a second look only repeats a grasp that missed.
                    box=c.ask(planner,frame,'pick up the '+dict(can='can',car='toy car',box='playing cards box')[kind]+' and put it in the basket',plans,move.tracked,env)if not plans else plans[0].get('source')
                    named=re.findall(r'\b(left|right) (?:arm|hand)\b',text);first=named[0]if named else None;ready=None
                    for b in things(frame,parts,kind,o,box if look==0 else None,text):
                        hand='left'if b.xy[0]<o.rail[0]else'right'
                        if first and hand!=first and len(set(named))==1 and not re.search(r'\b(?:other|another|opposite) (?:arm|hand)\b',text)and re.search(r'^(?:use|using|with|hold|grab|pick|take|lift)\b.*\b'+first+r' (?:arm|hand)\b.*basket',text):continue
                        e=dict(thing=b.xy.round(4).tolist(),size=[*b.size.round(3).tolist(),round(b.height,3)]);d.setdefault('tried',[]).append(e);got=plan_put(frame,move,cloud,good,b,kind,o,hand,e)
                        if got:ready=(b,hand,got);break
                    need(ready,'no way into the basket');b,hand,(q,w)=ready;way={k:(p,r)for k,p,r in w};d['hand']=hand
                    move.go(hand,*way['approach'],1.,'approach');move.go(hand,*way['lower'],1.,'lower',tolerance=.005,allow=.012);width=move.go(hand,*way['lower'],0.,'grasp',dwell=3)
                    if move.done:return
                    if width is None or width<.12:move.go(hand,*way['approach'],1.,'withdraw',allow=.05);raise PlanningError('nothing between the jaws')
                    move.go(hand,*way['lift'],0.,'lift');move.go(hand,*way['transport'],0.,'transport')
                    if move.done:return
                    need(env.proprio()[hand].opening>.12,'the thing was lost on the way')
                    move.go(hand,*way['place'],0.,'place',allow=.05)
                    if move.done:return
                    x,r,_=move.state(hand);gap=max(0.,2*(width*.055-.01));move.go(hand,x,r,c.command(min(.09,gap+q[8])),'release',dwell=3,allow=.05)
                    move.go(hand,*way['retract'],c.command(min(.09,gap+q[8])),'retract',allow=.03);put=hand
                    p,r=home[hand];move.go(hand,np.r_[p[:2],max(p[2],way['retract'][0][2])],r,1.,'clear',allow=.15)
                    if move.done:return
                    frame=env.observe();cloud,good,parts=s.scene(frame);o=find(frame,cloud,good,parts)
                if lift(move,frame,cloud,o,'left'if put=='right'else'right',d):return
            except PlanningError as e:
                d['missed']=str(e)
                if move.done or env.steps==0:break
                for h,v in env.proprio().items():
                    if v.opening<.9 and any(m['arm']==h for m in move.log)and not move.done:
                        x,r,_=move.state(h);move.go(h,x,r,1.,'release',dwell=3,allow=.1)
                        if not move.done:move.go(h,np.r_[x[:2],max(x[2],home[h][0][2])],r,1.,'retract',allow=.9)
                        if not move.done:move.go(h,*home[h],1.,'clear',allow=.9)
                if move.done:break
        raise PlanningError(detail['looks'][-1].get('missed','not finished'))
    return c.session(env,obs,obs.instruction,'basket6',run)
