"""One can from the table to a place beside the pot: select(text), rollout(...). Same interface as lid.py and pour.py.

The can is a closed upright cylinder that a hand can close on, the pot the largest filled disc seen from above. The model is asked only when more
than one can remains after the named hand, the named colour and the arm model. One wrist attitude serves the whole way, so the can stays upright."""
import re
import numpy as np
import cv2
import contact5 as c
import seen6 as s
from reach.kin import attitude
need=c.need;PlanningError=c.PlanningError
MOVE=r'\b(?:move|take|bring|set|put|place|position|transfer|drop|shift|relocate|carry|deposit|leave|rest|lay|get)\w*\b'
BESIDE=r'\b(?:near|next to|beside|by|close to|alongside|to the side of|adjacent to|at the side of)\b'
COLOUR=dict(red=((0,12),(168,180)),orange=((8,22),),yellow=((20,36),),green=((36,88),),blue=((90,130),),purple=((125,160),),pink=((150,175),))
ITEM=r"\b(?:can|(?:sauce|condiment) (?:container|holder|jar|tin)|container for (?:sauce|condiments?))\b"
def select(text):
    """Text only: one can (or sauce container) goes beside a pot. "Beside" must stand between the two nouns."""
    t=c.words(text)
    if re.search(r"\b(?:not|never|without|don t|avoid|cans|pour|open|stack|basket|instead|except)\b",t)or not re.search(MOVE,t):return False
    a=re.search(ITEM,t);pots=[m for m in re.finditer(r'\b(?:kitchen)?pots?\b',t)]
    if not a or not pots or a.start()>pots[-1].start():return False
    return any(m.start()>a.start()and any(m.start()<p.start()for p in pots)for m in re.finditer(BESIDE+r'|\bto the\b',t))or bool(re.search(r'\b(?:kitchen)?pots?\b.* s side\b',t))
def lid_disc(cloud,good,table_z):
    import lift6
    d=[(q,r)for q,r in lift6.discs(cloud,good,table_z)if .065<r<.135];need(d,'no pot seen');q,r=max(d,key=lambda v:v[1])
    need(all(r>1.15*r2 for q2,r2 in d if r2 is not r),'two vessels of the same size');return q,r
def cut_end(obs,cloud,b):
    """Centre and radius of a round top that the picture edge cuts: circle through the part of its outline that is a real outline."""
    top=b.mask&(cloud[...,2]>obs.table_z+b.height-.007);H,W=top.shape;inner=cv2.erode(top.astype('uint8'),np.ones((3,3),'uint8'),borderValue=1)>0
    v,u=np.nonzero(top&~inner);keep=(u>2)&(v>2)&(u<W-3)&(v<H-3);p=cloud[v[keep],u[keep],:2]
    if len(p)<14:return None
    import cylinder
    f=cylinder.fit(p)
    if not f or f['arc']<110 or f['p90']>(.004 if f['arc']>150 else .0025):return None
    return np.array(f['center']),f['r']+.002                       # pixel centres lie inside the outline
def cans(obs,cloud,good,parts,pot):
    out=[]
    for b in parts:
        a,l=b.size
        if l>.084 or not .070<b.height<.155 or np.linalg.norm(b.xy-pot)<.13:continue
        if b.edge:
            f=cut_end(obs,cloud,b)
            if f and .022<f[1]<.042 and np.linalg.norm(f[0]-b.xy)<.03:out.append((b,*f))
            continue
        if a<.044 or l>1.25*a:continue
        top=b.points[b.points[:,2]>obs.table_z+b.height-.007,:2].astype('f');(x,r)=cv2.minEnclosingCircle(top);x=np.array(x)
        hull=cv2.contourArea(cv2.convexHull(top))
        # A closed end: the seen top fills the circle around it, and the circle has the width of the body.
        if hull<.7*np.pi*r*r or not .36*l<r<.60*l or np.linalg.norm(x-b.xy)>.016:continue
        if (b.points[:,2]<obs.table_z+.5*b.height).sum()<20:continue
        out.append((b,(x+b.xy)/2 if np.linalg.norm(x-b.xy)<.008 else x,max(r,a/2)))
    return out
def tint(obs,b,text):
    """Share of the coloured pixels of the can that have a hue the sentence names before the word can. 1 when none is named."""
    m=re.search(ITEM,text);head=text[:m.start()]if m else text;named=[k for k in COLOUR if re.search(r'\b'+k+r'\b',head)]
    if not named:return 1.
    h,sat,v=cv2.cvtColor(obs.camera.rgb,cv2.COLOR_RGB2HSV)[b.mask].T;use=(sat>70)&(v>40)
    if use.sum()<20:return 0.
    return float(max(np.mean(sum((h[use]>=lo)&(h[use]<=hi)for lo,hi in COLOUR[k])>0)for k in named))
def plan(obs,env,arms,detail,cloud,good,b,xy,r,pot,R,state):
    """(hand, grip point, place point, waypoints) or None."""
    z0=obs.table_z;side=np.sign(xy[0]-pot[0]);hand='left'if side<0 else'right'
    if arms and hand!=arms:return None
    p=cloud[good&~b.mask];p=p[p[:,2]>z0+.012]
    level=p[(abs(p[:,1]-pot[1])<r+.03)&(np.linalg.norm(p[:,:2]-pot,axis=1)<R+.07)];out=side*(level[:,0]-pot[0]) # pot wall, rim or handle on this side
    wall=max(R,float(np.quantile(out,.98))if len(out)else R);spots=[]
    # "Beside": the gap to the pot is less than the width of the can. The middle of that range first.
    for gap in(1.2*r,.9*r,1.6*r,.6*r):
        for dy in(0.,-.012,.012):
            g=pot+np.array([side*(wall+r+gap),dy]);d=np.linalg.norm(p[:,:2]-g,axis=1)
            if not(d<r+.010).any():spots.append(g)
    if not spots:detail['why']='no free place';return None
    pinch=min(.62*b.height,b.height-.030);clear=z0+max(.05,float(np.quantile(p[np.linalg.norm(p[:,:2]-xy,axis=1)<.12][:,2],.99)-z0)if(np.linalg.norm(p[:,:2]-xy,axis=1)<.12).any()else 0)+pinch+.025
    # Carried straight over: everything lower than the bottom of the can along the way, the pot wall excluded by distance.
    out=c.body(.09);shut=c.body(2*r);mine=s.tree(p,xy);start=state(hand)[:2]
    # Inclined only in the plane that keeps the line between the jaws level: a round can is then held at one height on both sides.
    turn=np.arange(24)*np.pi/12;options=[(y,l,y)for l in(0.,.2,.35,.5,.65)for y in(turn if l else turn[:12])]
    for g in spots:
        d=g-xy;f=np.clip((p[:,:2]-xy)@d/max(1e-9,d@d),0,1);lane=p[np.linalg.norm(p[:,:2]-xy-f[:,None]*d,axis=1)<r+.012]
        high=max(clear,(float(np.quantile(lane[:,2],.995))if len(lane)else 0)+pinch+.015);there=s.tree(p,g)
        grip,put=np.r_[xy,z0+pinch],np.r_[g,z0+pinch+.004]
        def ways(o):
            rot=attitude(*o);return[('approach',np.r_[xy,high],rot),('lower',grip,rot),('lift',np.r_[xy,high],rot),('transport',np.r_[g,high],rot),('place',put,rot),('retract',np.r_[g,high],rot)]
        room=lambda o,w:min(c.clear(np.linspace(w[0][1],w[1][1],4),np.repeat(w[0][2][None],4,0),out,mine,.004),
                            c.clear(np.linspace(w[3][1],w[4][1],4),np.repeat(w[3][2][None],4,0),out,there,.004))
        # The palm must stay above the can when the wrist is inclined.
        cap=z0+b.height;palm=lambda o,w:float((w[1][1][2]+(out@w[1][2].T)[-8:,2]).min()-cap-.004)
        got=s.serve(hand,z0,options,ways,start,(room,palm),limit=6)
        if got:detail.update(yaw=float(got[0][0]),lean=got[0][1],azimuth=float(got[0][2]),spot=g.tolist(),wall=wall);return hand,pinch,got[1]
    detail['why']='no attitude serves the whole way';return None
def attempt(env,obs,move,detail,plans,planner,look):
    text=c.words(obs.instruction);cloud,good,parts=s.scene(obs);pot,R=lid_disc(cloud,good,obs.table_z);found=cans(obs,cloud,good,parts,pot)
    detail.update(pot=[*pot.round(4).tolist(),round(R,4)],cans=[[*x.round(4).tolist(),round(float(r),4),round(b.height,4)]for b,x,r in found]);need(found,'no closed can seen')
    arms=c.named_arm(obs.instruction);ready=[]
    for b,x,r in found:
        d={};got=plan(obs,env,arms,d,cloud,good,b,x,r,pot,R,move.state);t=tint(obs,b,text);d.update(can=x.round(4).tolist(),tint=round(t,2));detail.setdefault('tried',[]).append(d)
        if got:ready.append((t,b,x,r,got,d))
    need(ready,'no can that the hand can bring to the pot')
    best=max(v[0]for v in ready);ready=[v for v in ready if v[0]>.5*best]
    # Size of an ordinary can, the soft prior of twin_table.PROFILE. The recorded model boxes were right in two of five starts, so the model decides only a tie.
    from scripts import twin_eval as twin,twin_table as table
    small,_,tall=table.PROFILE['can'];far=lambda v:abs(np.log(2*v[3]/small))+abs(np.log(v[1].height/tall));ready.sort(key=far)
    ready=[v for v in ready if far(v)<far(ready[0])+.15]
    if len(ready)>1:
        box=c.ask(planner,obs,'pick up the can and move it to the pot',plans,move.tracked,env)
        score=[twin.overlap(box,v[1].box)if box else 0. for v in ready];detail['asked']=[round(v,2)for v in score]
        if max(score)>.3:ready=[ready[int(np.argmax(score))]]
    t,b,x,r,(hand,pinch,w),d=ready[0];detail.update(chosen=d,hand=hand)
    step=dict((k,(p,rot))for k,p,rot in w);go=lambda phase,opening,key=None,**kw:move.go(hand,*step[key or phase],opening,phase,**kw)
    go('approach',1.);go('lower',1.,tolerance=.005,allow=.012);width=go('grasp',0.,'lower',dwell=3,allow=.02)
    if move.done:return True
    if width is None or width<.12:
        go('withdraw',1.,'approach');raise PlanningError('nothing between the jaws')
    go('lift',0.);go('transport',0.);go('place',0.,tolerance=.005)
    if not move.done and env.proprio()[hand].opening<.12:raise PlanningError('the can was lost on the way')
    now=move.state(hand)[0];step['place']=(now if not move.done else step['place'][0],step['place'][1]);go('release',1.,'place',dwell=3);go('retract',1.);return True
def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    def run(move,detail,plans):
        detail['looks']=[];frame=obs
        for look in range(2):
            if look:
                frame=env.observe()
            if save_frame:save_frame(look,frame)
            d={};detail['looks'].append(d)
            try:
                if attempt(env,frame,move,d,plans,planner,look):return
            except PlanningError as e:
                d['missed']=str(e)
                if move.done or env.steps==0:break
                if any(v.opening<.9 for v in env.proprio().values()):           # still holding: open where it is lowest, then look again
                    for h,v in env.proprio().items():
                        if v.opening<.9 and any(m['arm']==h for m in move.log):
                            x,rot,_=move.state(h);move.go(h,x,rot,1.,'release',dwell=3,allow=.05)
                            if not move.done:move.go(h,x+[0,0,.06],rot,1.,'retract',allow=.5)
                if move.done:break
        raise PlanningError(detail['looks'][-1].get('missed','not moved'))
    return c.session(env,obs,obs.instruction,'canpot',run)
