"""Version 545 = 544 with one change of order: the fallback language model is asked before the arm makes a second look.
Inputs: instruction text, RGB-D, calibration, proprioception.

bench.evaluate asks the model only when the first dispatch returned without any motion. So the first dispatch never moves
for a second look; the second dispatch (the one with the model's command) may.

1 language   a paraphrase is rewritten to the canonical wording before any skill sees it (say544)
2 relation   the bowl named by its place is checked against metric depth and replaced when it is another bowl
3 depth eyes if no 543 skill applies, the same skills run again on detections made from depth, not colour
4 contact    the hand no longer presses on tall cartons, pots are lowered until they touch, mugs settle first
5 release    if the released object is still seen under the open hand it is put back and scraped off
"""
import re
from contextlib import contextmanager,ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from airdive.planner import PlanningError
from airdive_v3 import bowls,compound,fixtures,groceries as packages
from airdive_transfer import fixtures as hardware
from scripts import plus_carry,plus_ground,plus_visible
from scripts.plus_rules import project
import strategy,relations,depthvis as D,say544,pots as twin,exposure,packs544 as packs
norm=np.linalg.norm

# ---------------------------------------------------------------- 2 relation
def flat(xyz,lo,hi,small,large,n=70,square=.0):
    out=[]
    for p,c,d in fixtures._parts(xyz,(xyz[...,2]>lo)&(xyz[...,2]<hi),n):
        a,b=sorted(d[:2])
        if small<a and b<large and a>square*b:out.append(np.r_[c[:2],np.quantile(p[:,2],.98)])
    return out
def hob(xyz):
    """Footprint of the single burner stove with its knob strip. Returns the burner centre."""
    c=[m+[.043,0,.003]for _,m,d in fixtures._parts(xyz,(xyz[...,2]>.009)&(xyz[...,2]<.047),150)if .250<d[0]<.292 and .165<d[1]<.205 and .02<d[2]]
    return c if len(c)==1 else[]
def scene(obs):
    """Every tableware item from depth. Heights are above the table."""
    xyz=D.cloud(obs);r=D.rims(obs)
    bowl=[f['c']for f in r if f['r']>.0475];ram=[f['c']for f in r if f['r']<=.0475 and f['c'][2]<.056]
    plate=[p for p in relations.use_plate(dict(plate=[]),xyz,0.)]
    lifted=[]
    try:lifted=[c for c,_ in relations.by_ramekin(xyz,dict(ramekin=[],bowl=[]),0.,{})]
    except Exception:lifted=[]
    lifted=[c for c in lifted if all(norm(c[:2]-b[:2])>.03 for b in bowl)]
    return dict(xyz=xyz,bowl=bowl,ramekin=ram,plate=plate,lifted=lifted,
                cookie=flat(xyz,.009,.024,.038,.112,50),stove=flat(xyz,.021,.037,.13,.26,150)or hob(xyz))
def relation(text):
    m=re.search(r'black bowl (between|from table center|in the top drawer|next to the (?:plate|ramekin|cookie box)|on the (?:ramekin|cookie box|stove|wooden cabinet))',text)
    return m[1]if m and text.endswith('place it on the plate')else None
def named(rel,s):
    """The one bowl standing where the words say, or None when depth cannot single it out."""
    z=lambda lo,hi:[b for b in s['bowl']if lo<b[2]<hi]
    low=z(.038,.062)
    def nearest(q,far=.30):
        c=sorted(low,key=lambda b:norm(b[:2]-q[:2]))
        if not c or norm(c[0][:2]-q[:2])>far:return []
        return c[:1]if len(c)==1 or norm(c[1][:2]-q[:2])-norm(c[0][:2]-q[:2])>.03 else []
    if rel=='on the ramekin':c=s['lifted']
    elif rel=='on the cookie box':c=z(.062,.0745)
    elif rel=='on the stove':c=z(.0745,.095)
    elif rel=='in the top drawer':c=z(.19,.24)
    elif rel=='on the wooden cabinet':c=z(.255,.31)
    elif rel=='from table center':c=nearest(np.zeros(2),.16)
    elif rel=='next to the cookie box':c=low if len(low)==1 else[]
    elif rel=='next to the plate':c=nearest(s['plate'][0])if len(s['plate'])==1 else[]
    elif rel=='next to the ramekin':c=nearest(s['ramekin'][0])if len(s['ramekin'])==1 else[]
    elif rel=='between':
        c=[]
        if len(s['plate'])==len(s['ramekin'])==1:
            a,b=s['plate'][0][:2],s['ramekin'][0][:2];v=b-a
            for q in low:
                f=(q[:2]-a)@v/(v@v)
                if .15<f<.85 and norm(q[:2]-a-f*v)<.06:c.append(q)
    else:c=[]
    return c[0]if len(c)==1 else None
def aim(src,dst,ram,origin,rel):
    way=relations.preview(src,dst,ram,origin);yaw=way['yaw'];side=np.sign((way['approach'][:2]-src[:2])@np.array([-np.sin(yaw),np.cos(yaw)]))
    if rel=='in the top drawer':yaw,side=np.pi/2,1
    return dict(side=side,yaw=yaw)

# ---------------------------------------------------------------- 5 release
def under(servo,yaw,reach=.030):
    """Depth points between the open fingers, below the palm: an object that did not let go."""
    env=servo.env;hand=env.proprio()['right'].xyz;obs=env.observe();xyz=D.cloud(obs);z=xyz[...,2]+obs.table_z
    jaw=np.array([-np.sin(yaw),np.cos(yaw)]);d=xyz[...,:2]-hand[:2];along=d@jaw;across=d@np.array([jaw[1],-jaw[0]])
    m=np.isfinite(z)&(abs(along)<.024)&(abs(across)<reach)&(z<hand[2]-.018)&(z>hand[2]-.105)
    return int(m.sum())
STUCK=45
def scrape(servo,xy,low,high,yaw,log):
    """Set the object back down inside or on its goal, push it sideways off the palm and leave slowly."""
    log.append(dict(fix='scrape',step=servo.env.steps))
    def go(p,z,op,name,ang=yaw,limit=12):
        if not servo.done:
            before=len(servo.log)
            try:servo.move('right',np.r_[p,z],op,ang,name,tolerance=.006,limit=limit)
            except PlanningError:pass
    go(xy,low,1.,'set back',limit=22)
    for dx,dy,a in((.028,0,.35),(-.028,0,-.35),(0,.028,.35),(0,-.028,-.35)):go(np.asarray(xy)+[dx,dy],low,1.,'scrape off',yaw+a,8)
    go(xy,low,1.,'centre',limit=8);go(xy,high,1.,'leave',limit=26)

# ---------------------------------------------------------------- 4 contact
def carry_package(servo,obj,basket,base,offset,attempt,neighbours,native,log):
    """Tall flat-topped cartons: hold them high enough that the palm stays clear of the top."""
    tall=obj['height']>.115 and min(obj['size'])>.040 and obj['name']not in('ketchup','salad dressing','bbq sauce')
    use=obj
    real=servo.move
    lift=0.
    if tall:
        h=obj['height'];now=h*(.54 if h>.125 and min(obj['size'])<.048 else .64)-.003*attempt
        lift=max(0.,h-.037-now)
    state={}
    def move(arm,xyz,opening,yaw,name,**kw):
        xyz=np.array(xyz,float)
        if name in('lower','grasp','test lift','lift','transport','place','release','retract','empty grip','lost grip'):xyz[2]+=lift
        if name=='release':state.update(xy=xyz[:2].copy(),z=xyz[2],yaw=yaw)
        real(arm,xyz,opening,yaw,name,**kw)
        if name=='retract'and not servo.done and state:
            n=under(servo,yaw)
            if n>STUCK:
                log.append(dict(fix='stuck package',points=n))
                scrape(servo,state['xy'],base+basket['height']+.012,xyz[2],yaw,log)
    view=Moves(servo,move)
    if lift:log.append(dict(fix='palm clearance',mm=round(1000*lift,1),item=obj['name']))
    return native(view,use,basket,base,offset,attempt,neighbours)
class Moves:
    """A servo whose waypoints pass through a filter. Everything else is the original servo."""
    def __init__(s,servo,move):s.__dict__.update(_servo=servo,move=move)
    def __getattr__(s,k):return getattr(s._servo,k)
    def __setattr__(s,k,v):setattr(s._servo,k,v)
def handle_shift(mug):
    """Half way from the rim centre to the centre of the whole footprint, handle included."""
    d=mug.points[:,:2]-mug.xy;r=norm(d,axis=1);R=mug.size.mean()/2;far=d[r>R+.010]
    if len(far)<8:return np.zeros(2)
    u=far.mean(0)
    if norm(u)<.6*R:return np.zeros(2)
    u=u/norm(u);reach=np.quantile(far@u,.97)
    return -u*float(np.clip(.25*(reach-R),0,.010))
def carry_vessel(servo,source,height,yaw,destination,clearance,release,turn=0.,retreat=None,native=None,mugs=(),log=None):
    pot=retreat is not None;near=[m for m in mugs if norm(np.asarray(source)-m.xy)<m.size.mean()/2+.02]if not pot else[]
    if not pot and not near:return native(servo,source,height,yaw,destination,clearance,release,turn,retreat)
    shift=np.zeros(2)
    if near:
        shift=handle_shift(min(near,key=lambda m:norm(np.asarray(source)-m.xy)));release=release+.003
        log.append(dict(fix='mug footprint',mm=np.round(1000*shift,1).tolist()))
    else:
        # Lower to contact. The old goal stopped 1 cm above the hob and trusted the pot to drop.
        release=release-.016;log.append(dict(fix='pot contact'))
    real=servo.move
    def move(arm,xyz,opening,angle,name,**kw):
        if name=='transport':kw.update(tolerance=.004)
        if name=='place'and pot:kw.update(limit=26)
        real(arm,xyz,opening,angle,name,**kw)
    dest=np.asarray(destination,float)+shift
    ok=native(Moves(servo,move),source,height,yaw,dest,clearance,release,turn,retreat)
    if ok and pot and not servo.done:
        n=under(servo,yaw+turn,.085)
        if n>STUCK:
            log.append(dict(fix='stuck pot',points=n));scrape(servo,dest,release+.004,clearance,yaw+turn,log)
    return ok

# ---------------------------------------------------------------- 3 depth eyes
def caddy(xyz):
    """The desk caddy is a fixed product, 42 x 14 cm across its high dividers. When only its near right corner is in
    the picture, that corner fixes the rest. The low front board is what identifies it."""
    z=xyz[...,2];out=[]
    for p,c,d in fixtures._parts(xyz,(z>.012)&(z<.06)&(xyz[...,0]>-.62)&(xyz[...,0]<-.15)&(abs(xyz[...,1])<.5),80):
        front=np.quantile(p[:,0],.90);f=p[abs(p[:,0]-front)<.006]
        if d[0]<.02 and .13<d[1]<.45 and d[2]>.035 and len(f)>.9*len(p):out.append(np.array([front,np.quantile(f[:,1],.99)]))
    if len(out)!=1:return None
    return SimpleNamespace(points=np.zeros((1,3)),xy=out[0]+[-.071,-.208],size=np.array([.140,.423]),h=.176)
def eyes(obs,s,text):
    """Replacements for the colour-gated detectors, used only after 543 has declined to move."""
    t=obs.table_z;up=np.array([0.,0.,t]);cab=D.cabinet(s['xyz'])
    def locate(view):
        out={k:[p+up for p in s[k]]for k in('bowl','plate','cookie','ramekin','stove')}
        out['bowl']+=[p+up for p in s['lifted']]
        out['cabinet']=[] if cab is None else[np.r_[cab[0][:2],np.median(cab[0][2])+t]]
        return out
    bars=D.bars(obs)
    def handles(view):return bars
    def packet(xyz,rgb):
        c=[]
        for p,m,d in fixtures._parts(xyz,(xyz[...,2]>.009)&(xyz[...,2]<.040),28):
            a,b=sorted(d[:2]);h=np.quantile(p[:,2],.98)
            if abs(m[0])<.42 and abs(m[1])<.45 and .026<a<.056 and .055<b<.105 and .012<h<.035 and np.mean(abs(p[:,2]-h)<.004)>.3 and all(norm(m[:2]-q[:2])>.07 for q in s['bowl']+s['plate']):c.append(np.r_[m[:2],h*.55])
        return c[0]if len(c)==1 else None
    def bottle(xyz,rgb):return hardware._neck(xyz)
    def shelf(xyz,rgb):
        c=[m for p,m,d in fixtures._parts(xyz,(xyz[...,2]>.20)&(xyz[...,2]<.38),100)if .20<d[0]<.37 and .06<d[1]<.19 and .04<d[2]<.14]
        return c[0]if len(c)==1 else None
    def knob(view,*,vertical=False):
        c=[]
        xyz=D.cloud(view)
        for lo in(.032,.040,.047):
            for p,m,d in fixtures._parts(xyz,(xyz[...,2]>lo)&(xyz[...,2]<.078),16):
                dx,dy,dz=(d[1],d[0],d[2])if vertical else d
                if .045<dx<.115 and .011<dy<.04 and .008<dz<.042 and any(norm(m[:2]-q[:2])<.24 for q in s['stove']):c.append(m+up)
            if c:break
        return c[0]if len(c)==1 else None
    def ring(view,reference=None):
        out=exposure_ring(view,reference)
        if out is not None:return out
        c=[p for p in relations.use_plate(dict(plate=[]),D.cloud(view),0.)if reference is None or norm(p[:2]-reference)<.14]
        return(c[0][:2],.066)if len(c)==1 else None
    parts0=compound._parts
    def parts(view,lo,hi,*a,**kw):
        out=parts0(view,lo,hi,*a,**kw)
        if 'book'in text and(lo,hi)==(.145,.22)and not any(o.size[1]>.25 for o in out):
            c=caddy(D.cloud(view));out=list(out)+([c]if c is not None else[])
        return out
    exposure_ring,exposure_burner=exposure.ring,exposure.burner
    def burner(view):
        out=exposure_burner(view)
        return out if out is not None else(s['stove'][0][:2]if len(s['stove'])==1 else None)
    return[lambda:patch.object(compound,'_parts',parts),lambda:patch.object(bowls,'locate',locate),lambda:patch.object(fixtures,'handles',handles),
        lambda:patch.object(fixtures,'_packet',packet),lambda:patch.object(fixtures,'_bottle',bottle),lambda:patch.object(fixtures,'_shelf',shelf),
        lambda:patch.object(fixtures,'knob',knob),lambda:patch.object(exposure,'ring',ring),lambda:patch.object(exposure,'burner',burner)]

@contextmanager
def installed(audit):
    log=audit.setdefault('fix',[]);dispatch0=strategy.dispatch;transfer0=bowls.transfer;carry0=packages.carry;vessel0=compound._carry;cups0=compound._cups
    busy=[False];looked=[False];calls=[0];task={}
    def transfer(servo,src,dst,**kw):
        """Overrule the source only when depth shows one bowl in the named place and it is a different one."""
        want=task.pop('want',None)
        if want is not None and norm(want[:2]-src[:2])>.035:
            log.append(dict(fix='relation',rel=task['rel'],moved_mm=round(1000*float(norm(want[:2]-src[:2])))))
            src=want;kw.update(aim(want,dst,task['ram'],servo.env.proprio()['right'].xyz,task['rel']))
        return transfer0(servo,src,dst,**kw)
    def carry(servo,obj,basket,base,offset,attempt,neighbours):return carry_package(servo,obj,basket,base,offset,attempt,neighbours,carry0,log)
    def cups(obs,servo,text):
        old=task.get('mugs');task['mugs']=compound._rims(obs)
        try:return cups0(obs,servo,text)
        finally:task['mugs']=old
    def vessel(servo,source,height,yaw,destination,clearance,release,turn=0.,retreat=None):
        return carry_vessel(servo,source,height,yaw,destination,clearance,release,turn,retreat,vessel0,task.get('mugs')or(),log)
    def dispatch(obs,servo,route,events,pots=None):
        if busy[0]:return dispatch0(obs,servo,route,events,pots)
        busy[0]=True
        try:return act(obs,servo,route,events,pots)
        finally:busy[0]=False
    def act(obs,servo,route,events,pots):
        calls[0]+=1;start=servo.env.steps   # steps already spent holding still for the model are not motion
        text=strategy.command(obs.instruction);say=say544.canonical(text)
        if say is not None and say[0]!=text:log.append(dict(fix='language',said=say[0]));text=say[0];obs=replace(obs,instruction=text)
        rel=relation(text);s=None
        if rel:
            s=scene(obs);want=named(rel,s)
            if want is not None:task.update(want=want+[0,0,obs.table_z],rel=rel,ram=[p+[0,0,obs.table_z]for p in s['ramekin']])
        both=twin.matches(text)and not servo.log
        if both and twin.handle(obs,servo,text,events):route.append('double pot');log.append(dict(fix='pair planner first'));return 'double pot',None
        ans=dispatch0(obs,servo,route,events,pots)
        moved=servo.env.steps!=start or servo.log
        if ans!=(None,'no applicable skill')or moved and not plus_carry.items(text)or servo.done:return ans
        if rel and task.get('want')is not None:
            plate=s['plate']or[p-[0,0,obs.table_z]for p in bowls.locate(obs)['plate']]
            if len(plate)==1:
                w=task.pop('want');dst=plate[0]+[0,0,obs.table_z];log.append(dict(fix='depth bowl',rel=rel))
                transfer0(servo,w,dst,**aim(w,dst,task['ram'],obs.arms['right'].xyz,rel));return 'bowls',None
        s=s or scene(obs)
        goals=plus_carry.items(text)
        if goals:
            if servo.env.steps and any(m['phase']!='uncover'for m in servo.log):return ans
            try:box=plus_carry.detect(obs).get('basket')
            except PlanningError:box=None
            if packs.load(obs,servo,goals,packages.carry,box):log.append(dict(fix='depth packages'));return 'groceries',None
            return ans
        trail=[]
        with ExitStack()as st:
            for f in eyes(obs,s,text):st.enter_context(f())
            log.append(dict(fix='depth eyes'));again=dispatch0(obs,servo,trail,events,pots)
            if again==(None,'no applicable skill')and not servo.log and calls[0]>1 and not looked[0]and servo.env.max_steps-servo.env.steps>150:
                # Safe default: raise and withdraw the hand, then look once more without the arm in the picture.
                looked[0]=True;log.append(dict(fix='second look'));p=servo.env.proprio()['right'].xyz
                servo.move('right',np.r_[p[0]-.05,p[1]+(.16 if p[1]>=0 else-.16),p[2]+.10],1.,0.,'clear view',tolerance=.03,limit=24)
                view=replace(servo.env.observe(),instruction=text)
        if len(log)and log[-1]=={'fix':'second look'}:
            s=scene(view)
            again=dispatch0(view,servo,trail,events,pots)
            if again==(None,'no applicable skill'):
                with ExitStack()as st:
                    for f in eyes(view,s,text):st.enter_context(f())
                    again=dispatch0(view,servo,trail,events,pots)
        if again==(None,'no applicable skill')and not servo.log:log.pop();return ans
        route.extend('depth '+t for t in trail);return again
    with ExitStack()as st:
        for m,n,v in((strategy,'dispatch',dispatch),(bowls,'transfer',transfer),(packages,'carry',carry),(compound,'_carry',vessel),(compound,'_cups',cups)):st.enter_context(patch.object(m,n,v))
        yield
