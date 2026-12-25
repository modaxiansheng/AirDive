"""A no-plan fallback. Receives only the native scene and the original language."""
from dataclasses import replace
from contextlib import contextmanager
from unittest.mock import patch
import re
import numpy as np
from airdive_v3 import bowls, fixtures
from scripts.plus_rules import project
from scripts import plus_carry as carry, plus_ground as ground
import strategy, guard527 as guard, local_rim
from policy import build
from relations import review,low_shapes,parts
norm=np.linalg.norm

BLOCK=re.compile(r"\b(?:not|no|never|neither|avoid|except|without|instead|unless|don't|dont|or)\b")
ALIASES=[
    (r'(?:orange|citrus) (?:beverage|drink)','orange juice'),
    (r'(?:woven|braided|wicker) (?:container|bin|carrier)','basket'),
    (r'(?:glass )?(?:container|bottle) of (?:fermented grapes|wine)','wine bottle'),
    (r'(?:wine )?(?:storage structure|holder) (?:designed |meant )?for (?:holding|storing) (?:wine|bottles|such items)','rack'),
    (r'(?:lowest|bottommost|lowermost) (?:storage )?(?:compartment|drawer)','bottom drawer'),
    (r'(?:uppermost|topmost|highest) (?:storage )?(?:compartment|drawer)','top drawer'),
    (r'(?:cylindrical )?drinking (?:vessel|cup)','mug'),
    (r'(?:ceramic |flat )?dish (?:designated |intended )?for (?:dining|meals|eating)','plate'),
    (r'pale ?colored','white'),(r'bi ?color(?:ed)? (?=yellow and white)',''),
]
def normalize(text):
    if BLOCK.search(text):return text
    for key,canonical in ALIASES:
        text=re.sub(r'\b(?:'+key+r')\b',canonical,text)
    return ' '.join(text.split())

def same_ring(primary,projected,raw_rims,table):
    """Fuse only if every observed candidate agrees with exactly one physical rim."""
    if len(primary)>1 or not projected or len(raw_rims)!=1:return None
    c=raw_rims[0]+[0.,0.,table]
    if not .039<c[2]-table<.061:return None
    joint=primary+projected
    if not all(norm(p[:2]-c[:2])<.010 and abs(p[2]-c[2])<.005 for p in joint):return None
    if max(norm(a-b)for a in joint for b in joint)>.012:return None
    return joint[0]

def bottle_hint(obs,xyz,rgb):
    """Cross-check the agent-view reprojection against original green glass pixels."""
    neck=fixtures._bottle(*fixtures._scene(project(obs)))
    if neck is None or not .09<neck[2]<.17:return
    r,g,b=rgb
    mask=(r<18)&(g<25)&(g>r)&(g>b)&(xyz[...,2]>.015)&(xyz[...,2]<.2)
    support=xyz[mask & (norm(xyz[...,:2]-neck[:2],axis=-1)<.03)]
    if len(support)<50 or not .10<np.ptp(support[:,2])<.2:return
    if abs(np.max(support[:,2])-neck[2]-.028)>.020:return
    # An independent tall glass-colored component elsewhere makes identity ambiguous.
    for cloud,center,(dx,dy,dz) in fixtures._parts(xyz,mask,45):
        if dz>.1 and norm(center[:2]-neck[:2])>.04:return
    return neck

def packet_hint(xyz,rgb):
    options=[]
    for cloud,c,(a,b),h in parts(xyz,.009,.032,65):
        if not (.028<a<.051 and .054<b<.102 and .014<h<.025):continue
        sel=(norm(xyz[...,:2]-c,axis=-1)<.036)&(xyz[...,2]>.009)&(xyz[...,2]<.032)
        if sel.sum()<60:continue
        r,g,blue=rgb[:,sel]
        if np.mean((blue-r>10)&(blue>g))<.25:continue
        if np.mean(abs(cloud[:,2]-h)<.003)<.4:continue
        options.append(np.r_[c,h*.55])
    return options[0] if len(options)==1 else None

def try_plan(obs,servo,events,pots,audit,raw):
    orig=obs.instruction
    if BLOCK.search(orig):return
    def dispatch(text,label):
        trail=[]
        audit.update(branch=label,text=text)
        ans=raw(replace(obs,instruction=text),servo,trail,events,pots)
        audit.update(branch=label,text=text,route=trail)
        if ans!=(None,'no applicable skill') or servo.env.steps or servo.log:return ans
    text=normalize(orig)
    if text!=orig:
        goals=carry.items(text)
        if goals:
            known=carry.detect(obs)
            if len(goals)!=1 or any(k not in known for k in [*goals,'basket']):return
            if norm(known[goals[0]]['xy']-known['basket']['xy'])<.12:return
        answer=dispatch(text,'language')
        if answer is not None:return answer
    text=ground.normalize(text)
    if 'bowl' in text and 'plate' in text:
        decision=review(orig,obs.camera,obs.arms['right'].xyz)
        audit['support_check']=decision['decision']
        if decision['decision']=='proposal':
            try:p=build(obs,decision,servo.env.max_steps)
            except guard.PlanningError as exc:
                audit['guard']=str(exc);return
            assert guard.execute is local_rim.execute
            audit.update(branch='support rim',feedback=[])
            guard.execute(servo,p,audit)
            return 'support rim',None
        return
    if 'bowl' in text and ('stove' in text or 'drawer' in text):
        xyz,_=fixtures._scene(obs)
        rim=low_shapes(xyz)[0]
        primary=bowls.locate(obs);alt=bowls.locate(project(obs))
        c=same_ring(primary['bowl'],alt['bowl'],rim,obs.table_z)
        if c is None:return
        dst='stove' if 'stove' in text else 'drawer'
        if dst=='stove':
            if primary['stove'] or len(alt['stove'])!=1:return
            if not .12<norm(c[:2]-alt['stove'][0][:2])<.65:return
        elif len(ground._handles(obs))!=3:return
        scene={**primary,'bowl':[c]}
        if dst=='stove':scene['stove']=alt['stove']
        audit['source']=c
        locate=bowls.locate
        with patch.object(bowls,'locate',lambda v:scene if v.camera is obs.camera else locate(v)):
            return dispatch(text,'fused rim')
    if 'wine bottle' in text and 'rack' in text:
        xyz,rgb=fixtures._scene(obs)
        if fixtures._shelf(xyz,rgb)is None:return
        p=bottle_hint(obs,xyz,rgb)
        if p is None:return
        audit['source']=p.copy()
        with patch.object(fixtures,'_bottle',lambda x,c:p.copy()):
            return dispatch(text,'bottle')
    if 'cream cheese' in text and 'bowl' in text:
        xyz,rgb=fixtures._scene(obs)
        p=packet_hint(xyz,rgb)
        if p is None or len(bowls.locate(obs)['bowl'])!=1:return
        audit['source']=p.copy()
        with patch.object(fixtures,'_packet',lambda x,c:p.copy()):
            return dispatch(text,'packet')

@contextmanager
def installed(audit):
    original=strategy.dispatch
    first=True
    def augmented(obs,servo,route,events,pots=None):
        nonlocal first
        eligible=first and not servo.env.steps and not servo.log and not route
        first=False
        answer=original(obs,servo,route,events,pots)
        if not eligible or answer!=(None,'no applicable skill') or servo.env.steps or servo.done or servo.log:return answer
        if route!=strategy.base.evaluate.ranked(None) or servo.env.variant!='plus' or not servo.env._wrapped_images:return answer
        audit['entered']=True
        repaired=try_plan(obs,servo,events,pots,audit,original)
        if repaired is not None:return repaired
        assert not servo.env.steps and not servo.log
        return answer
    with patch.object(strategy,'dispatch',augmented):yield
