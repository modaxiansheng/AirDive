"""One place that switches the fixes on, in the only order that works, and says in the record what each of them did.

fixes.json is part of the seal: true or false per fix. A fix that is off is not even imported. With the names of NEW all false the
program is rt763merge, whose fixes and order are unchanged.

Order and why:
  edges, patch, relay   all wrap compose559.sequence, each for its own kind of sentence (deposit / marked, pad / pair)
  relook before bind    relook replaces twin_F._series, bind wraps it
  contact, relay, route wrap entry676.rollout from the inside to the outside; route only labels what the others take
  small, door, lift, slender  after bind, relay and route: they replace functions of the program below for a few kinds of sentence, or only
                        act after it has refused
  the ten skills of skills764.py  one dispatcher around all of these: a sentence that a skill selects never reaches the program below
  shake, rel752, dual743 are the outer wrappers of rt758merge and rt762reach, unchanged"""
import json
import skills764
from hashlib import sha256
from pathlib import Path
D=Path(__file__).resolve().parent
ORDER=('edges','patch','relook','contact','relay','route','bind')
FILES=dict(shake=('shake761',),edges=('edges',),patch=('patch',),relook=('relook',),contact=('contact5','lid','pour'),relay=('relay','relay_body'),route=('route',),bind=('bind',),
    small=('place6',),door=('hinge6',),lift=('lift6',),slender=('bottles6',),**skills764.FILES)
REPAIRS=('small','door','lift','slender');NEW=(*REPAIRS,*skills764.SKILLS)
_on=None
def switches():
    v=json.loads((D/'fixes.json').read_bytes())
    if set(v)!=set(FILES)or not all(type(x)is bool for x in v.values()):raise ValueError('fixes.json')
    return v
def label(text,old=False):
    """What the installed program will do with a sentence. Text only. old=True: what rt763merge does with it (check/routes.py compares
    this with its registered routes and with its own answers on 192 other sentences)."""
    import entry676,compose559,integrated,rel752,twin_F,carry,paired,without_worker,tray
    from scripts import twin_eval as twin
    from airdive.planner import PlanningError
    on=dict(_on or{});on.update({n:False for n in NEW}if old else{})
    try:
        q=compose559.parse(text);old=twin_F.parse472(text);spec=rel752.relation_request(text,twin_F.parse472)
        scope=bool(spec and spec['side']in('left','right')and not carry.relevant(spec)and(old is None or rel752.parse(text,twin_F.parse472)))
        role=paired.request(text)
        out=dict(tray=bool(tray.instructions(text)),dispatch=entry676.choose(text),branch=q.op if q else'prior',prior=integrated.route(text),
            relation=dict(side=spec['side'],arm=spec['arm'],normalized=old is None)if scope else None,dual=role[0]if role and q and q.op=='bilift'else None,
            model=not without_worker.select(text))
        it=twin_F.intent(text)
        out['reads']=[None if q is None else[q.op,list(q.items),q.target],None if it is None or old is not None else[it.source,it.receiver],None if old is None else[old['source'],old['side'],old['reference']],list(twin.operation(text))]
    except PlanningError as e:return dict(refused=str(e))
    out['contact']=None;out['relay']=False                    # reads: a side relation is asked for first, the intent counts only without one
    if on.get('contact'):
        import lid,pour
        out['contact']='lid'if lid.select(text)else'pour'if pour.select(text)else None
    if not out['contact']:
        c=skills764.claims(text,[n for n in skills764.SKILLS if on.get(n)])
        if c:out['contact']=skills764.SKILLS[c[0]]
    if on.get('relay')and not out['contact']:
        import relay
        out['relay']=relay.request(text)is not None
    return out
def _watch(bind):
    """bind keeps the program's choice or not: note which, against what the base would have chosen from the same answer."""
    resolve,choose=bind._base['resolve'],bind.choose;box=lambda p:None if p is None else[[round(float(v),1)for v in q.box]if q is not None else None for q in p]
    last=[None]
    def spy(obs,parts,roles,plan=None):
        last[0]=None;last[0]=resolve(obs,parts,roles,plan);return last[0]
    def noted(obs,parts,roles,plan,note):
        pair=None
        try:pair=choose(obs,parts,roles,plan,note);return pair
        finally:note.update(base_pair=box(last[0]),changed=box(pair)!=box(last[0]))
    bind._base['resolve'],bind.choose=spy,noted
def acted(r,cleared=0,cut_hands=0):
    """{fix: what it did} for one record. A fix that was installed and changed nothing is not in it.
    Two limits. route: a sentence it only reads differently is known from the registered routes (old and new reading), not from here.
    relook also acts by refusing a command before it moves; that shows as 'rejected by the arm model' or 'already failed here'."""
    out={};plans=r.get('plans')or[]
    if(r.get('shake630')or{}).get('used'):out['shake']='shake'
    v=[p['edges']for p in plans if p.get('edges')]+([r['edges']]if r.get('edges')else[])
    cut=(r.get('rel742')or{}).get('cut')
    if v or cut:out['edges']=dict(notes=len(v),cut=bool(cut)or any('cut'in x for x in v))
    v=[p['patch5']for p in plans if p.get('patch5')]
    if v:out['patch']=[dict(route=x.get('route'),base_refused=x.get('refused_first'),tilt=x.get('tilt'))for x in v]
    v=r.get('relook')or{};said=[str(p['rejected'])for p in plans if p.get('rejected')]
    if str(r.get('recovery_route')).startswith('blocks'):cut_hands=0        # blocks are found by colour in the uncut picture
    told=[x for x in said if'rejected by the arm model'in x or'already failed here'in x]
    if v.get('notes')or v.get('looks')or told or cleared or cut_hands:out['relook']=dict(cleared=cleared,cut=cut_hands,notes=len(v.get('notes')or[]),looks=len(v.get('looks')or[]),refused=len(told))
    if'contact5'in r:out[skills764.fix_of(r['contact5'].get('skill'))]=dict(skill=r['contact5'].get('skill'),refusal=(r['contact5'].get('detail')or{}).get('refusal'))
    v={k:(r[k].get('refused')or'moved')for k in('relay','relay_front','relay_second')if isinstance(r.get(k),dict)}
    if'contact5'not in r and any(m.get('phase')in('front','raise')for m in r.get('moves')or[]):v['lateral']='front'
    if v:out['relay']=v
    v=r.get('route_v5')or{}
    if v.get('skill')or v.get('notes')or v.get('faults'):out['route']=dict(skill=v.get('skill'),notes=len(v.get('notes')or[]))
    v=[p['hinge6']for p in plans if p.get('hinge6')]
    if v:out['door']=dict(first=v[0].get('first'),angles=len(v[0].get('angles')or[]))
    v=[x for p in plans for x in p.get('lift6_notes')or[]if'refused'not in x]
    if v:out['lift']=dict(notes=len(v),first=v[0].get('refused_first'))
    if r.get('bottles6'):out['slender']=r['bottles6']
    if(r.get('place6')or{}).get('notes'):out['small']=dict(notes=len(r['place6']['notes']))
    v=r.get('bind')or{};c=v.get('choices')or[];n=sum(bool(x.get('changed'))for x in c);k=sum('steeper'in x for x in c)
    if n or k or v.get('asked')or any(q[0]=='source'for q in v.get('ruled_out')or[]):out['bind']=dict(changed=n,steeper=k,asked=v.get('asked',0),after_stall=len(v.get('ruled_out')or[]))
    return out
def errors(r):
    """Internal faults that a fix swallowed: the start then ran partly without it."""
    v=r.get('relook')or{};out=['relook arm model '+str(x['arm_model'])for x in v.get('notes')or[]if isinstance(x,dict)and'arm_model'in x]
    if((r.get('contact5')or{}).get('detail')or{}).get('internal'):out.append('contact5 '+str(r['contact5']['skill'])+' '+str(r['contact5']['detail']['internal'])[-200:])
    return out+['route '+str(x)[:200]for x in(r.get('route_v5')or{}).get('faults')or[]]
_cleared=[0,0]
def _count(relook):
    """relook moves the hands out of the picture and cuts them out of the depth before a later look, without a note of its own: count both."""
    def counted(f):
        def run(servo,*a,**k):
            n=len(servo.log)
            try:return f(servo,*a,**k)
            finally:_cleared[0]+=len(servo.log)>n
        return run
    def cut(obs,posture):
        out=clean(obs,posture);_cleared[1]+=bool(posture)and out[1]is not None and bool(out[1].any());return out
    clean=relook.without_hands
    relook.park,relook.set_down,relook.without_hands=counted(relook.park),counted(relook.set_down),cut
def _notes(base,on):
    """place6 and bottles6 keep their notes in a list of their own."""
    def rollout(env,obs,*a,**k):
        if on['small']:import place6;place6.NOTES.clear();place6._roles[0]=None
        if on['slender']:import bottles6;bottles6.NOTES.clear()
        out=base(env,obs,*a,**k)
        if on['small']and place6.accepts(obs.instruction):out['place6']=dict(notes=list(place6.NOTES))
        if on['slender']and bottles6.NOTES:out['bottles6']=list(bottles6.NOTES)
        return out
    return rollout
def build(skill):
    """Install what is switched on and return the rollout. Robot files are read here, before any observation exists."""
    global _on
    if _on is not None:raise RuntimeError('built twice')
    import importlib,rel752,dual743
    on=_on=switches()
    for n in ORDER:
        if on[n]:m=importlib.import_module('contact5'if n=='contact'else n);m.install(skill)if n=='contact'else m.install()
    if on['relook']:_count(importlib.import_module('relook'))
    if on['bind']:_watch(importlib.import_module('bind'))
    if on['edges']:importlib.import_module('edges').geometry()
    for n in REPAIRS:
        if on[n]:importlib.import_module(FILES[n][0]).install()
    if on['small']or on['slender']:skill.rollout=_notes(skill.rollout,on)
    if any(on[n]for n in skills764.SKILLS):skills764.install(skill,[n for n in skills764.SKILLS if on[n]])
    run=skill.rollout
    if on['shake']:
        import shake761
        shake761.geometry();run=shake761.wrap(run)
    run=dual743.wrap(rel752.wrap(run))
    stamp=dict(on=on,order=[n for n in(*ORDER,*NEW)if on[n]],sha={f:sha256((D/(f+'.py')).read_bytes()).hexdigest()for n in FILES if on[n]for f in FILES[n]})
    def wrapped(env,obs,*a,**k):
        _cleared[:]=0,0;out=run(env,obs,*a,**k);out['fixes763']=dict(stamp,acted=acted(out,*_cleared),errors=errors(out));return out
    return wrapped
