"""A pair of shoes into an open box, toes to the side the sentence names: select(text), rollout(...). Same interface as lid.py.

The table level is measured here from the depth image: the adapter only looks for a table between 0.67 and 0.79 m, and a lower one is reported as
the first thing found above 0.67 m, so that shoes on it count as part of the table. Each shoe is held across its middle, turned about the
vertical axis and let down beside the middle line of the box. As a pair is worn, the shoe that stood on the left goes to the left of the toes."""
from dataclasses import replace
import re
import numpy as np
import contact5 as c
import seen6 as s
from reach.kin import attitude
need=c.need;PlanningError=c.PlanningError
TOE=r'\b(?:tips?|toes?|heads?|fronts?|noses?)\b'
def side(text):
    """-1 for toes to the left, +1 to the right, None when the sentence does not say."""
    t=c.words(text);out=set()
    for m in re.finditer(TOE,t):
        w=re.search(r'\b(left|right)(?:wards?)?\b(?!\s+(?:arm|hand|shoe|gripper))',t[m.end():m.end()+45])or re.search(r'\b(left|right)(?=(?:ward)?s?\s*$)',t[max(0,m.start()-14):m.start()])
        if w:out.add(w.group(1))
    if not out:
        m=re.search(r'\b(left|right)\s+(?:facing|pointing)\b|\b(?:facing|pointing|point|face)\s+(?:to\s+)?(?:the\s+)?(left|right)\b(?!\s+(?:arm|hand|gripper))',t)
        if m:out.add(m.group(1)or m.group(2))
    return None if len(out)!=1 else-1. if out=={'left'}else 1.
def select(text):
    t=c.words(text);shoe=re.search(r'\b(?:shoes?|sneakers?|boots?|footwear|trainers?|loafers?)\b(?!\s*box)',t)
    box=re.search(r'\b(?:shoe\s*box|box)\b',t);one=re.search(r'\b(?:one|single|left|right) (?:shoe|sneaker|boot)\b',t)and not re.search(r'\b(?:two|both|pair|shoes)\b',t)
    return bool(shoe and box and not one and side(text)is not None and not re.search(r"\b(?:not|never|without|except|only|mat|rack|out of|(?:open|close|remove|lift) (?:the|a) (?:\w+ ){0,3}(?:lid|box)|from (?:the|a) (?:\w+ ){0,3}box)\b",t))
def level(cloud,good):
    """Height of the largest flat level seen, and the share of the picture it takes."""
    z=cloud[...,2];z=z[np.isfinite(z)&(z>.45)&(z<.95)];h,e=np.histogram(z,np.arange(.45,.951,.002));k=np.convolve(h,np.ones(4),'same');v=e[int(np.argmax(k))];near=abs(z-v)<.008;return float(np.median(z[near])),near.sum()/cloud[...,2].size
def see(frame):
    cloud,good=c.cloud(frame);z,share=level(cloud,good);need(share>.12,'no table level');obs=replace(frame,table_z=z);cloud,good,parts=s.scene(obs);return obs,cloud,good,parts
class Item:pass
def find_box(obs,cloud,good,parts):
    out=[]
    for b in parts:
        a,l=b.size
        if not(.14<a<.30 and .20<l<.42 and .06<b.height<.16):continue
        t=np.array([np.cos(b.yaw),np.sin(b.yaw)]);n=np.array([-t[1],t[0]]);rel=b.points[:,:2]-b.xy;x=rel@t;all_=cloud[...,:2]-b.xy;mid=(abs(all_@t)<.38*l)&(abs(all_@n)<.36*a)&good
        rim=b.points[:,2]>obs.table_z+b.height-.012
        # Open: the middle lies low, and the high part runs along the outline.
        if mid.sum()<80 or np.quantile(cloud[mid,2],.1)>obs.table_z+.5*b.height or np.ptp(x[rim])<.8*l:continue
        o=Item();o.xy,o.t,o.n,o.long,o.half,o.top,o.floor,o.mask,o.body=b.xy,t,n,l,a/2,obs.table_z+b.height,float(max(obs.table_z,np.quantile(cloud[mid,2],.1))),b.mask,b;out.append(o)
    need(len(out)==1,'open box: '+str(len(out)));o=out[0];rel=cloud[...,:2]-o.xy;o.over=(abs(rel@o.t)<o.long/2+.01)&(abs(rel@o.n)<o.half+.01)&good;return o
def shoes(obs,parts,box):
    """Shoes on the table. Parts of one shoe that the opening splits off are joined."""
    use=[b for b in parts if b is not box.body and b.height<.15];out=[]
    use=[b for b in use if (abs((b.xy-box.xy)@box.t)>box.long/2-.005 or abs((b.xy-box.xy)@box.n)>box.half-.005)]
    use.sort(key=lambda b:-b.mask.sum());taken=[False]*len(use)
    for i,b in enumerate(use):
        if taken[i]or not(.10<b.size[1]<.32 and .045<b.size[0]<.095 and .05<b.height):continue
        p=[b.points];t=np.array([np.cos(b.yaw),np.sin(b.yaw)]);n=np.array([-t[1],t[0]])
        for j in range(len(use)):
            r=use[j].xy-b.xy
            if j!=i and not taken[j]and use[j].size[1]<.10 and abs(r@t)<b.size[1]/2 and abs(r@n)<b.size[0]/2+.012:p.append(use[j].points);taken[j]=True
        p=np.concatenate(p);import cv2
        xy,wh,a=cv2.minAreaRect(p[:,:2].astype('f'));k=Item();k.points=p;k.edge=b.edge;k.wide,k.long=np.sort(wh);yaw=np.deg2rad(a)+(np.pi/2 if wh[0]<wh[1]else 0)
        t=np.array([np.cos(yaw),np.sin(yaw)]);xy=np.array(xy);x=(p[:,:2]-xy)@t;z=p[:,2]-obs.table_z
        ends=[np.quantile(z[g],.9)if(g:=(x*e>.5*k.long-.035)).sum()>8 else np.nan for e in(-1,1)]
        k.ends=ends;k.xy,k.yaw=xy,yaw;k.height=float(np.quantile(z,.99));k.mask=b.mask;k.cut=0;k.toe=None;k.lean=0.
        # The toe is closed and low. The heel half is higher on average, holds the highest part and ends in the collar: three signs of one fact, as metres.
        line=[np.quantile(z[g],.9)if(g:=(abs(x-v*k.long)<.05*k.long)).sum()>5 else np.nan for v in np.arange(-.45,.5,.1)]
        if np.isfinite(line).sum()>7 and np.all(np.isfinite(ends)):
            k.lean=float((np.nanmean(line[5:])-np.nanmean(line[:5]))/.016+np.median(x[z>.8*k.height])/.02+(ends[1]-ends[0])/.03)/3
            if abs(k.lean)>.2 and not b.edge:k.toe=yaw if k.lean<0 else yaw+np.pi
        k.t=t;k.table_z=obs.table_z;taken[i]=True
        if b.edge or k.long>.16:out.append(k)
    return out
def profile(k,e,table_z):
    """Height every 2 cm from one end (e=-1 or 1) inwards."""
    x=.5*k.long-e*((k.points[:,:2]-k.xy)@k.t);z=k.points[:,2]-table_z
    return np.array([np.quantile(z[g],.9)if(g:=(x>=v)&(x<v+.02)).sum()>4 else np.nan for v in np.arange(0,.16,.02)])
def complete(obs,k,other):
    """A shoe cut by the picture edge. The two shoes of a pair are alike: the whole one gives the length and says which end is the visible one."""
    if not k.edge:return k
    if other is None or other.toe is None or k.long>other.long-.008:
        if abs(k.lean)>.2 and(other is None or k.long>other.long-.008):k.toe=k.yaw if k.lean<0 else k.yaw+np.pi
        return k
    ends=[k.xy+e*k.long/2*k.t for e in(-1,1)];H,W=obs.camera.rgb.shape[:2];px=c.pixel(obs.camera,np.array([[*e,obs.table_z+.03]for e in ends]))
    room=np.minimum.reduce([px[:,0],px[:,1],W-px[:,0],H-px[:,1]]);keep=1-int(np.argmin(room));e=(-1,1)[keep];mine=profile(k,e,obs.table_z);nose=1 if other.t@[np.cos(other.toe),np.sin(other.toe)]>0 else-1
    use=np.arange(0,.16,.02)+.02<k.long;miss=[np.nanmean(abs(mine-profile(other,v,other.table_z))[use])for v in(nose,-nose)]
    k.ends=miss
    if min(miss)>.012 or max(miss)<1.4*min(miss):return k
    out=k.t*e;k.xy=ends[keep]-out*other.long/2;k.long=other.long;k.toe=float(np.arctan2(*(out if miss[0]<miss[1]else-out)[::-1]));k.cut=1;return k
def skirt(points,z0,top):
    p=points[points[:,2]>top-.02];return np.concatenate([points]+[np.c_[p[:,:2],p[:,2]-d]for d in(.01,.02,.03,.04,.05)if d<top-z0])
def plan(obs,move,cloud,good,k,box,sign,hand,last,other,detail,parts):
    z0=obs.table_z;goal=float(np.arctan2(*(box.t*(1 if box.t[0]*sign>0 else-1))[::-1]));g=np.array([np.cos(goal),np.sin(goal)]);left=np.array([-g[1],g[0]])
    turn=(goal-k.toe+np.pi)%(2*np.pi)-np.pi;inner=box.half-.005;mine=k.points;near=np.linalg.norm(mine[:,:2]-k.xy,axis=1)<.022;crown=float(np.quantile(mine[near,2],.8)-z0)if near.sum()>10 else.6*k.height
    pinch=float(np.clip(crown-.018,.028,.060));m=np.zeros(good.shape,bool);rest=cloud[good];d=rest[:,:2]-k.xy;t=np.array([np.cos(k.yaw),np.sin(k.yaw)]);n=np.array([-t[1],t[0]])
    own=(abs(d@t)<k.long/2+.012)&(abs(d@n)<k.wide/2+.012);rest=rest[~own&(rest[:,2]>z0+.010)];around=s.tree(rest,k.xy);inside=skirt(cloud[box.over],box.floor,box.top);start=move.state(hand)[:2]
    tall=s.tree(inside,box.xy);where=-1. if hand=='right'else 1.;w=k.wide;detail.update(turn=round(turn,3),pinch=pinch,crown=crown)
    pads=[(y,0.)for y in(k.yaw,k.yaw+np.pi)]
    wide=min(.09,w+.026)
    def ways(q):
        y,l,off,low,more,sh=q;rot=attitude(y,l,y);laid=attitude(y+turn,l,y+turn);spot=box.xy+left*where*off;zf=box.floor+low+pinch;high=max(box.top+.03+pinch,z0+.13+pinch)
        a=k.xy+t*sh;v=g*sh if np.cos(k.toe-k.yaw)>0 else-g*sh;p=spot+v
        half=attitude(y+turn/2,l,y+turn/2)
        return[('approach',np.r_[a,z0+pinch+.10],rot),('lower',np.r_[a,z0+pinch],rot),('lift',np.r_[a,high],rot),('turn',np.r_[(a+p)/2,high],half),('transport',np.r_[p,high],laid),('place',np.r_[p,zf],laid),('retract',np.r_[p,high],laid)]
    pick=lambda q,v:c.clear(np.linspace(v[0][1],v[1][1],4),np.repeat(v[0][2][None],4,0),c.body(.09),around,.001)
    drop=lambda q,v:c.clear(np.linspace(v[4][1],v[5][1],5),np.repeat(v[4][2][None],5,0),c.body(min(.09,w+q[4])),tall,.001)
    offs=(.5*inner,.5*inner-.004,.5*inner-.008)if last else(.5*inner-.002,.5*inner-.006,.5*inner+.002)
    for l in(0.,.2,.35,.5):
        got=s.serve(hand,z0,[(y,l,off,low,more,sh)for low in(.006,.018,.030,.045,.060)for more in(.022,.012)for off in offs for sh in(0.,.015,-.015)for y,_ in pads],ways,start,(pick,drop),limit=10)
        if got:detail.update(yaw=float(got[0][0]),lean=l,off=got[0][2],low=got[0][3],more=got[0][4],shift=got[0][5]);return got
    return None
def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    sign=side(obs.instruction)
    def run(move,detail,plans):
        frame,done=obs,[];home={h:move.state(h)[:2]for h in c.HANDS};detail['looks']=[];size=None;misses=0
        while len(done)<2:
            if detail['looks']:frame=env.observe()
            if save_frame and len(detail['looks'])<2:save_frame(len(detail['looks']),frame)
            d={};detail['looks'].append(d);view,cloud,good,parts=see(frame);d['level']=view.table_z;box=find_box(view,cloud,good,parts);d['box']=dict(xy=box.xy.round(4).tolist(),yaw=round(float(np.arctan2(*box.t[::-1])),3),half=round(float(box.half),3),floor=round(box.floor-view.table_z,3),top=round(box.top-view.table_z,3))
            ks=shoes(view,parts,box);todo=[h for h in('left','right')if h not in done];by={}
            sides={h:[k for k in ks if((k.xy-box.xy)[0]>0)==(h=='right')]for h in('left','right')};far=lambda k:float(np.linalg.norm(k.xy-box.xy))
            if sides['left']and sides['right']:                      # a pair looks alike; what the picture cuts off is not held against it
                odd=lambda a,b:(0 if a.edge or b.edge else abs(a.long-b.long)/.02+abs(a.wide-b.wide)/.01)+abs(a.height-b.height)/.01+.5*(a.edge+b.edge)
                by['left'],by['right']=min(((a,b)for a in sides['left']for b in sides['right']),key=lambda v:odd(*v)+(far(v[0])+far(v[1]))/.10)
            else:
                for h,v in sides.items():by[h]=min(v,key=lambda k:far(k)/.10+(abs(k.height-size.height)/.01+(0 if k.edge else abs(k.long-size.long)/.02)if size else 0))if v else None
            if by['left']and by['right']:size=by['left']if not by['left'].edge else by['right']
            got=None
            for h in todo:
                need(by[h]is not None,'no shoe on the '+h);k=complete(view,by[h],size if size is not by[h]else None);e=dict(shoe=h,xy=k.xy.round(4).tolist(),long=round(float(k.long),3),wide=round(float(k.wide),3),ends=np.round(k.ends,3).tolist(),toe=k.toe,cut=k.cut,sign=round(k.lean,2));d.setdefault('seen',[]).append(e)
                need(k.toe is not None,'toe and heel look alike');got=plan(view,move,cloud,good,k,box,sign,h,bool(done),None,e,parts)
                if got:break
            need(got,'no way into the box');q,w=got;way={n:(p,r)for n,p,r in w}
            try:
                move.go(h,*way['approach'],1.,'approach');move.go(h,*way['lower'],1.,'lower',tolerance=.005,allow=.012);width=move.go(h,*way['lower'],0.,'grasp',dwell=3)
                if move.done:return
                if width is None or width<.12:move.go(h,*way['approach'],1.,'withdraw',allow=.05);raise PlanningError('nothing between the jaws')
                move.go(h,*way['lift'],0.,'lift');move.go(h,*way['turn'],0.,'turn',allow=.05);move.go(h,*way['transport'],0.,'transport');need(move.done or env.proprio()[h].opening>.12,'the shoe was lost on the way')
                move.go(h,*way['place'],0.,'place',allow=.05)
                if move.done:return
                x,r,_=move.state(h);gap=max(0.,2*(width*.055-.01));o=c.command(min(.09,gap+q[4]));move.go(h,x,r,o,'release',dwell=3,allow=.05);move.go(h,*way['retract'],o,'retract',allow=.03);done.append(h)
                p,r=home[h];move.go(h,np.r_[p[:2],max(p[2],way['retract'][0][2])],r,1.,'clear',allow=.15)
                if move.done:return
            except PlanningError as x:
                d['missed']=str(x);misses+=1
                if move.done or misses>2:raise
                p,r,_=move.state(h);move.go(h,p,r,1.,'release',dwell=3,allow=.1);move.go(h,np.r_[p[:2],max(p[2],home[h][0][2])],r,1.,'retract',allow=.9);move.go(h,*home[h],1.,'clear',allow=.9)
                if move.done:return
    return c.session(env,obs,obs.instruction,'shoes6',run)
