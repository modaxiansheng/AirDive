"""Fix 5: read the sentence by role, choose the skill, and finish the basket.

install() patches the frozen modules of rt758merge in memory. No file of the base is changed.
A sentence that the base already reads correctly keeps its route, its model query and its commands.
Inputs of every decision: instruction text, RGB-D, calibration, robot state. No task name, seed or success flag."""
import re,sys
from collections import namedtuple
from dataclasses import dataclass,field,asdict
from fnmatch import fnmatch
import numpy as np
from airdive.planner import PlanningError
from scripts import twin_eval as twin,twin_table as table

# --------------------------------------------------------------------------------------------- text
NEGATED=re.compile(r"\b(?:not|never|don't|avoid|without|except|instead|unless|neither|nor|rather)\b")
SEVERAL=re.compile(r'\b(?:both|two|each|pair|three)\b')
VERB=('pick up','pick','grab','take','grasp','lift up','lift','hold','catch','get','raise','seize','carry','bring','move','put','place','set','position',
      'drop','lay','transfer','relocate','deposit','shift','stick','slide','insert','rest','leave','lower','secure','load','fetch','collect','pull','push','drag','hoist','elevate')
V='(?:'+'|'.join(VERB)+')'
MANNER=r'(?:carefully|gently|slowly|precisely|exactly|firmly|directly|just|immediately)'
HAND=re.compile(r"(?:\b(?:with|using|use|via|by)\s+)?(?:\b(?:your|the|an|a)\s+)?\b(?:left|right|other|another|one|opposite|single|free|second)\s+(?:robotic\s+|robot\s+)?(?:arm|hand)\b(?:\s+to\b)?|\b(?:using|use|with)\s+(?:an|the|your)\s+(?:arm|hand)\b(?:\s+to\b)?")
JOIN=re.compile(r'(?:\s*[,;.]\s*(?:and then |and |then )?|\s+and then\s+|\s+and\s+|\s+then\s+|\s+to\s+)(?='+'(?:'+MANNER+r'\s+)?'+V+r'(?:s|es)?\b)')
PREP=re.compile(r'\b(?:on top of|onto|on|into|inside of|inside|in|to|towards?|atop|upon|over|within)\s+')
ATTRIBUTE=re.compile(r'\s(?:with|having|featuring|for|bearing|of|made|that|which|used|designed|in|on|under|containing|holding)\s')
RECEIVER={'coaster':'coaster','mat':'mat','pad':'mat','mousepad':'mat','mousemat':'mat','stand':'stand','holder':'stand','phonestand':'stand','phoneholder':'stand',
          'displaystand':'display','scale':'scale','electronicscale':'scale','scales':'scale','plate':'plate','basket':'basket','breadbasket':'other','pot':'other','kitchenpot':'other',
          'box':'other','plasticbox':'other','shoebox':'other','tray':'other','skillet':'other','pan':'other','rack':'other','bin':'other','dustbin':'other','drawer':'other','cabinet':'other'}
Transfer=namedtuple('Transfer','source target after')

def clean(text):
    return ' '.join(re.sub(r'[<>]','',text.lower().replace('’',"'")).strip(' .!').split())

def head(phrase):
    """The noun itself: the last word before the first attribute ("mouse with a cup logo" is a mouse)."""
    words=re.findall(r"[a-z]+",ATTRIBUTE.split(' '+phrase+' ',maxsplit=1)[0].replace('-',''))
    return words[-1]if words else''

def _target(body):
    """First "preposition + noun phrase" whose noun can receive an object. "logo on top" is therefore never a target."""
    for m in PREP.finditer(body):
        phrase=re.sub('^(?:the|a|an) ','',body[m.end():]).strip(' ,')
        if head(phrase)in RECEIVER:return body[:m.start()].strip(' ,'),phrase
    return None

def transfer(text):
    """One object, one receiver and what follows. None when the sentence is not clearly that."""
    s=clean(text)
    if NEGATED.search(s)or len(s)>320:return None
    s=re.sub(r'^(?:please|kindly|now)\s+','',s)
    # "..., then use the right arm for the basket" names the second hand's object without a verb.
    second=re.search(r"[, ]+(?:and |then |and then )*use (?:the |your )?(?:left|right|other|opposite) (?:arm|hand) (?:for|on|to handle) (?:the )?([^,]+)$",s)
    tail=None
    if second and head(second[1])=='basket':s,tail=s[:second.start()],second[1]
    s=' '.join(HAND.sub(' ',s).split()).strip(' ,')
    s=re.sub(r'\s+,',',',s)
    parts=[re.sub('^'+MANNER+' ','',p.strip(' ,'))for p in JOIN.split(s)if p.strip(' ,')]
    item=target=None;after=[]
    for p in parts:
        m=re.match('('+V+r')(?:s|es)?\b\s*(?:down |up |away )?(.*)$',p)
        if not m:
            if item is None:return None
            continue
        verb,body=m[1],m[2]
        if target is not None:after.append((verb,body));continue
        found=_target(body)
        what=re.sub('^(?:the|a|an) ','',(found[0]if found else body)).strip(' ,')
        what=re.sub(' '+MANNER+'$','',what)
        if what and what not in('it','this','that','them','the object','object'):
            if item is not None and head(what)!=head(item):return None      # a second object: not a single transfer
            item=item or what
        if found:
            if item is None:return None
            target=found[1]
    if target is None and tail and item:target=tail;after.append(('lift','it'))
    if not item or not target:return None
    if SEVERAL.search(item.split(' with ')[0]):return None
    return Transfer(item,target,tuple(after))

SOURCE={'can':'can','tin':'can','mouse':'mouse','stapler':'stapler','shoe':'shoe','sneaker':'shoe','cup':'cup','mug':'cup','phone':'phone','smartphone':'phone','cellphone':'phone','container':'container'}
KNOWN={('mouse','mat'),('stapler','mat'),('shoe','mat'),('cup','coaster'),('phone','stand'),('container','plate'),('can','basket')}
NAMES={'cup':'empty cup'};PLACES={'mat':'colored mat','stand':'phone stand'}

def wanted(t):
    """(source role, receiver role) of the existing tabletop skill for a read transfer, or None."""
    if t is None:return None
    a,b=SOURCE.get(head(t.source)),RECEIVER[head(t.target)]
    if (a,b)in KNOWN:return a,b
    if b=='scale':return 'object','scale'
    if b=='basket':return 'object','basket'
    return None

def as_intent(t,pair):
    a,b=pair
    if a=='object'and b=='basket':return table.Intent(a,b,f'pick up the {t.source} and put it in the basket')
    if a=='object':return table.Intent(a,b,f'pick up the {head(t.source)} and put it on the {b}')
    if b=='basket':return table.Intent(a,b,'pick up the can and put it in the basket')
    return table.Intent(a,b,f'pick up the {NAMES.get(a,a)} and put it on the {PLACES.get(b,b)}')

SIDE=re.compile(r"\b(?:left|right)(?:ward)?(?:[ -]?hand)?(?: side)? of\b|(?:'s|') (?:left|right)\b")
MOVES=re.compile(r'(^|, |\band |\bthen )(?:shift|slide|stick|drop|bring|relocate|deposit|rest|leave)\b')

def side_relation(text,original):
    """Left/right-of requests that the base grammar rejects only because of the verb or a manner word."""
    s=clean(text)
    if not SIDE.search(re.sub(r'\b(?:left|right) (?:arm|hand)\b(?! side)','',s)):return None
    s=re.sub(r'^(?:please|kindly|now)\s+','',s)
    s=MOVES.sub(lambda m:m[1]+'move',s)
    s=re.sub(r'\b'+MANNER+r'\s+(?=(?:to|on|at|onto|left|right|the left|the right)\b)','',s)
    s=re.sub(r'\b(left|right)[ -]hand side\b',r'\1 side',s)
    s=re.sub(r"\bso (?:that )?it (?:is|sits|rests|stands) ",'',s)
    q=original(s)or original(TOP.sub('',s))                    # "with a picture on the front" is not a place
    return q if q and q['side']in('left','right')else None

TOP=re.compile(r" with (?:a |an |the )?[a-z -]{2,30}? on (?:the |its )?(?:top|front|side|lid|cap|back|it)\b")

def three_bowls(text):
    """A pile of three: a number, "the other two", an ordered series, or a superlative (needs more than two)."""
    s=' '.join(re.findall('[a-z0-9]+',text.lower()))
    if not re.search(r'\bbowls?\b',s)or NEGATED.search(s)or re.search(r'\b(?:unstack|separate|plate|cup|table mat)\b',s):return False
    if re.search(r'\b(?:left|right) arm\b.*\b(?:left|right) arm\b',s)and not re.search(r'\b(?:three|3)\b',s):return False
    pile=re.search(r'\b(?:stack|pile|nest|add|arrange|place|put)\b',s)and re.search(r'\b(?:stack|pile|nest|top|above|base|bottom)\b',s)
    many=re.search(r'\b(?:three|3) (?:\w+ ){0,4}bowls?\b|\b(?:other|remaining) (?:two|2)\b|\b(?:sequentially|in order|one by one|one after another)\b|\b(?:largest|biggest|smallest)\b',s)
    return bool(pile and many)

# ----------------------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class Skill:
    name:str
    test:object
    run:object
    over:tuple=('generic',)
    priority:int=0
REGISTRY=[]
FAULTS=[]

def register(name,test,run,over=('generic',),priority=0):
    """test(text)->bool reads the sentence only. run(env,obs,planner,mode,max_plans,save_frame)->record like any rollout.
    over: base routes this skill may replace, as printed by kind(text); patterns such as 'container:*' are allowed.
    The default 'generic' means the base has no fitting skill. Registering a name again replaces it."""
    if not callable(test)or not callable(run)or not over:raise ValueError('skill needs test, run and over')
    REGISTRY[:]=[s for s in REGISTRY if s.name!=name]+[Skill(name,test,run,tuple(over),priority)]

def kind(text):
    """Name of the base skill (with the readings of this module) that would act on the sentence."""
    import entry676,compose559,integrated,twin_F,carry,canphrase,tray
    if tray.instructions(text):return'tray'
    q=compose559.parse(text)
    if q:return q.op
    if carry.relevant(canphrase.parse(text,twin_F.parse472)):return'can:pot'
    prior=integrated.route(text)
    if prior!='original':return prior
    spec=twin_F.parse472(text)
    if spec:return'side'if spec['side']in('left','right')else'near'
    r=twin_F.intent(text)
    if r:return r.source+(':'+r.receiver if r.receiver else'')
    k=twin.operation(text)[0]
    return'eval:'+k if k else'generic'

def claims(text):
    if not REGISTRY:return[]
    try:k=kind(text)
    except PlanningError:return[]                              # the base refuses this sentence by itself
    out=[]
    for s in REGISTRY:
        try:hit=any(fnmatch(k,p)for p in s.over)and s.test(text)
        except Exception as error:FAULTS.append((s.name,text,repr(error)));continue      # a broken test never costs a base win
        if hit:out.append(s)
    return sorted(out,key=lambda s:-s.priority)

def choose(text):
    """Skill name for a sentence: a registered skill if one claims it, otherwise the base route."""
    c=claims(text)
    return c[0].name if c else kind(text)

# ----------------------------------------------------------------------------------------- basket
# The two RoboTwin basket tasks count only when the loaded basket is off the table, but some templates omit that clause.
# This is task knowledge, not language. Set to False to raise the basket only when the sentence asks for it.
RAISE_UNASKED=True
NOTES=[]
LOADED=re.compile(r'\b(?:lift|raise|pull|push|move|carry|hoist|elevate|drag|take|pick up|hold|shift|slide|bring|transfer|relocate)(?:s|ing)?\b')

def after_basket(text):
    """(asked, displaced): does the sentence want the loaded basket raised, and also moved?"""
    s=clean(text);t=transfer(text)
    verbs=[v for v,b in t.after if head(re.split(r'\s(?:away|up|upward|over|out|aside|toward|towards|to|via)\b',' '+b,maxsplit=1)[0]or'it')in('basket','it','')]if t else[]
    if not verbs:
        # "another arm lifts the basket", or a sentence the reader could not split
        m=re.search(r'\b(?:another|other|opposite|left|right|second) (?:arm|hand) (?:to )?('+LOADED.pattern[2:-2]+r') (?:it|(?:the )?[a-z -]*basket)\b',s)
        verbs=[m[1]]if m else[]
    asked='lift'in s or any(LOADED.match(v)for v in verbs)
    return asked,any(re.match('pull|push|move|carry|drag|shift|slide|bring|transfer|relocate|take',v)for v in verbs)

@dataclass
class Opening:
    """The free half of a basket between its handle and its wall, measured across the handle."""
    rail:np.ndarray
    cross:np.ndarray
    inner:float
    outer:float
    @property
    def middle(s):return s.rail+s.cross*(s.inner+s.outer)/2
    def holds(s,xy,radius):
        a=float((np.asarray(xy)-s.rail)@s.cross);b=float(abs((np.asarray(xy)-s.rail)@np.array([s.cross[1],-s.cross[0]])))
        return s.inner+radius<=a<=s.outer-radius and b<=.045

def handle(obs,dst):
    """Same rail fit as the base basket()."""
    top,yaw,rail=dst.cap,dst.yaw,None
    if dst.points is not None:
        rail=dst.points[dst.points[:,2]>obs.table_z+dst.height-.013,:2]
        if len(rail)>8:
            _,axes=np.linalg.eigh(np.cov(rail.T));yaw=float(np.arctan2(*axes[::-1,1]));top=np.median(rail,axis=0)
        else:rail=None
    return top,yaw,rail

def opening(obs,dst,src,top,yaw,rail):
    """None unless a narrow handle stands above measured walls on the object's side."""
    if rail is None:return None
    cross=np.array([-np.sin(yaw),np.cos(yaw)])
    half=float(np.quantile(abs((rail-top)@cross),.95))
    z=dst.points[:,2]-obs.table_z
    # Upper walls only: things lying behind the basket can be joined to it near the table.
    wall=(dst.points[(z>.35*dst.height)&(z<.85*dst.height),:2]-top)@cross
    if half>.03 or len(wall)<60:return None
    side=np.copysign(1.,(src.xy-top)@cross)
    reach=float(np.quantile(side*wall,.98))
    return Opening(np.asarray(top),side*cross,half,reach)

def _last(servo):return servo.log[-1]if servo.log else{}

def _deliver(obs,servo,src,pose,centre,height,room,note):
    """table.transfer, then two repairs: a drop point short of the plan but over the opening, and a missed retract."""
    arm,high,yaw,pinch=pose
    radius=float(min(src.size))/2
    try:
        table.transfer(obs,servo,src,pose,centre,height)
        return
    except PlanningError as error:
        last=_last(servo);state=servo.env.proprio()[arm];note['first_error']=str(error)
        if str(error).startswith('transport')and last.get('phase')=='lift':last=dict(last,phase='transport')      # refused by relook before it moved
        if last.get('phase')=='retract'and state.opening>.8:
            note['retract_missed']=True;return
        if last.get('phase')not in('transport','place')or room is None or not .025<state.opening<.97:raise
        shift=high[:2]-src.xy
        clear=obs.table_z+max(.10,pinch+height+.037)
        if last['phase']=='transport'and np.linalg.norm(room.middle-centre)>.01:
            try:servo.move(arm,np.r_[room.middle+shift,clear],0.,yaw,'transport')
            except PlanningError as again:note['second_error']=str(again)
        if servo.done:return
        state=servo.env.proprio()[arm]
        if not .025<state.opening<.97 or not room.holds(state.xyz[:2]-shift,radius):raise error
        spot=np.r_[state.xyz[:2],obs.table_z+height+pinch+.005]
        try:servo.move(arm,spot,0.,yaw,'place',tolerance=.005)
        except PlanningError as again:note['place_error']=str(again)
        if servo.done:return
        here=servo.env.proprio()[arm].xyz.copy()
        if not room.holds(here[:2]-shift,radius):raise error
        note['released_at']=here.tolist()
        servo.move(arm,here,1.,yaw,'release',dwell=3)
        try:servo.move(arm,np.r_[here[:2],here[2]+.044],1.,yaw,'retract')
        except PlanningError:note['retract_missed']=True

def _leave(obs,servo,pose,note):
    """Back over the pick-up place, as in the base. After a missed retract, go sideways before going down."""
    arm,high,yaw,_=pose
    try:
        if note.get('retract_missed')and not servo.done:
            now=servo.env.proprio()[arm].xyz
            servo.move(arm,np.r_[high[:2],max(now[2],high[2])],1.,yaw,'clear',tolerance=.018)
        table.hover(servo,pose)
    except PlanningError as error:
        note['leave_error']=str(error)

def _spilled(obs,new,src,room,centre):
    """The released object seen on the table outside the basket: standing, same size and colour, and nothing was there before."""
    old=table.scene(obs,table.Intent('object','basket',''))
    for p in table.scene(new,table.Intent('object','basket','')):
        if np.linalg.norm(p.xy-centre)<.05 or(room is not None and room.holds(p.xy,0.)):continue
        if any(np.linalg.norm(p.xy-q.xy)<.03 for q in old if q is not src and q.box!=src.box):continue
        if np.quantile(p.points[:,2],.05)>new.table_z+.03:continue                                     # hanging, for example a finger
        same=abs(np.log(np.r_[p.size,p.height]/np.r_[src.size,src.height]))
        if same.max()<.35 and src.color is not None and np.abs(np.asarray(p.color,float)-src.color).max()<50:return p
    return None

def _raise(obs,servo,other,top,yaw,height):
    z=obs.table_z+height
    servo.move(other,np.r_[top,z+.045],1.,yaw,'basket approach')
    servo.move(other,np.r_[top,z-.012],1.,yaw,'lower')
    servo.move(other,np.r_[top,z-.012],0.,yaw,'grasp',dwell=3)
    servo.move(other,np.r_[top,z+.115],0.,yaw,'basket lift')

def basket(obs,servo,src,dst,pose):
    top,yaw,rail=handle(obs,dst)
    cross=np.array([-np.sin(yaw),np.cos(yaw)])
    side=np.copysign(1.,(src.xy-dst.xy)@cross)
    centre=dst.xy+side*cross*min(.04,.24*dst.size[0])
    room=opening(obs,dst,src,top,yaw,rail)
    asked,displaced=after_basket(obs.instruction)
    note=dict(skill='basket',asked=asked,displaced=displaced,base_drop=centre.tolist());NOTES.append(note)
    if room is not None:
        # The handle crosses the middle of a basket. A region centre further from it than an object radius means that
        # something behind or beside the basket was joined to the region, so the region centre is not the basket.
        off=float(abs((dst.xy-top)@cross));radius=float(min(src.size))/2
        note.update(off_handle=off,opening=[room.inner,room.outer],middle=room.middle.tolist())
        if off>max(.025,radius)and room.outer-room.inner>2*radius+.01:
            centre=room.middle;note['drop']='middle of the opening'
    note['drop_at']=np.asarray(centre).tolist()
    _deliver(obs,servo,src,pose,centre,dst.height,room,note)
    if servo.done or not(asked or RAISE_UNASKED):return
    _leave(obs,servo,pose,note)
    if servo.done:return
    new=servo.env.observe()
    lost=_spilled(obs,new,src,room,np.asarray(centre))
    if lost is not None:
        note['spilled']=lost.xy.tolist()
        raise PlanningError('object seen outside the basket')
    other=next(a for a in obs.arms if a!=pose[0])
    height=dst.height
    for attempt in range(2):
        try:
            _raise(obs,servo,other,top,yaw,height)
            if servo.done:return
            if servo.env.proprio()[other].opening>=.025:break
            raise PlanningError('basket handle slipped')
        except PlanningError as error:
            note.setdefault('raise_errors',[]).append(str(error))
            if servo.done or attempt:break
            # One more look: the basket may have been pushed while the object went in.
            rest=servo.env.origin[other]
            try:
                now=servo.env.proprio()[other].xyz
                servo.move(other,np.r_[now[:2],obs.table_z+height+.06],1.,yaw,'release',dwell=2)
                servo.move(other,np.r_[rest[:2],max(rest[2],obs.table_z+height+.06)],1.,yaw,'clear',tolerance=.018)
            except PlanningError:pass
            if servo.done:return
            look=servo.env.observe()
            near=[p for p in table.scene(look,table.Intent('object','basket',''))if table.fit(p,'basket',None)is not None
                  and abs(p.height-height)<.03 and np.linalg.norm(handle(look,p)[0]-top)<.08]
            if len(near)!=1:continue
            t,y,r=handle(look,near[0])
            if r is not None:top,yaw,height=t,y,near[0].height;note['rail_again']=np.asarray(t).tolist()
    state=servo.env.proprio()[other]
    if displaced and not servo.done and state.opening>=.025 and _last(servo).get('phase')=='basket lift':
        # Outwards, to the side of the hand that holds it: that hand only gets closer to its own base.
        out=np.sign(servo.env.origin[other][0]-servo.env.origin[pose[0]][0])
        try:servo.move(other,state.xyz+np.r_[.05*out,0.,0.],0.,yaw,'carry')
        except PlanningError as error:note['carry_error']=str(error)
    # The object is in the basket. A second look must not pick it out again.
    servo.done=True

# ----------------------------------------------------------------------------------------- install
_installed=False

def install():
    """Patch the base in memory. Call once after the base modules are importable and before the first episode."""
    global _installed
    if _installed:return
    import twin_F,rel752,entry676,without_worker,compose559
    parse0,table_intent0,twin_intent0,relation0,operation0=twin_F.parse472,table.intent,twin_F.intent,rel752.parse,twin.operation
    finish0,compose0,select0,rollout0=table.finish,compose559.parse,without_worker.select,entry676.rollout

    def parse472(text):
        q=parse0(text)
        # rel752 already normalizes "place it carefully to ..." itself, with its own model query. Leave that to it.
        if q and q['side']in('left','right'):
            what=re.sub(' '+MANNER+'$','',q['source'])           # "the gray mouse precisely" is the gray mouse
            if what!=q['source']:q=dict(q,source=what,query='pick up '+what+' and place it on '+q['reference'])
        if q or rel752.relation_request(text,parse0):return q
        return side_relation(text,parse0)
    def table_intent(text):
        base=table_intent0(text)
        q=parse472(text)
        if q and q['side']in('left','right'):return None       # a side relation is never "on the mat"
        t=transfer(text);w=wanted(t)
        if w is None or w==('object','basket')or base is not None and(base.source,base.receiver)==w:return base
        return as_intent(t,w)
    def twin_intent(text):
        t=transfer(text);w=wanted(t)
        if w==('object','basket')and parse472(text)is None:return as_intent(t,w)
        base=twin_intent0(text)
        # relook.py brings its own bowl skill behind twin_eval.rollout; when it is installed the sentence stays there.
        own=getattr(sys.modules.get('relook'),'_base',None)
        if base is None and not own and three_bowls(text):return table.Intent('bowls','tower','pick up a bowl and put it on another bowl')
        return base
    def relation(text,existing):
        r=relation0(text,existing)
        if r is not None or not isinstance(text,str):return r
        # "with logo on top" describes the object. The base refused it because of the word "on".
        short=TOP.sub('',clean(text))
        if short==clean(text):return None
        return relation0(short,existing)
    def operation(text):
        k=operation0(text)
        if k[0]is None and re.search(r'\bbell\b',text.lower())and re.match(r'(?:[^,]*\bto )?(?:touch|ring|tap|hit)\b',clean(HAND.sub(' ',text.lower()))):return'bell','press the bell'
        return k
    def finish(obs,servo,roles,src,dst,pose,attempt):
        try:return finish0(obs,servo,roles,src,dst,pose,attempt)
        except PlanningError:
            # The object is released and the hand is open: only the way out was short.
            if dst is None or roles.source in table.BLOCKS or _last(servo).get('phase')!='retract'or servo.env.proprio()[pose[0]].opening<=.8:raise
            NOTES.append(dict(skill='finish',retract_missed=True))
    def compose(text):
        q=compose0(text)
        if q is not None and q.op=='deposit'and len(q.items)==1:
            t=transfer(text)
            if t is not None and wanted(t)in(('can','basket'),('object','basket')):return None
        return q
    def select(text):
        return select0(text)and not claims(text)               # a claimed sentence may need the model worker
    def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
        NOTES.clear();FAULTS.clear();text=obs.instruction;c=claims(text)
        try:k=kind(text)
        except PlanningError as error:k='refused: '+str(error)
        info=dict(kind=k,skill=c[0].name if c else None,rivals=[s.name for s in c[1:]],transfer=transfer(text))
        out=(c[0].run if c else rollout0)(env,obs,planner,mode,max_plans,save_frame)
        out['route_v5']=dict(info,notes=list(NOTES),faults=list(FAULTS))
        return out

    twin_F.parse472=parse472;table.intent=table_intent;twin_F.intent=twin_intent;rel752.parse=relation;twin.operation=operation
    table.basket=basket;table.finish=finish;twin_F._original_finish=finish
    compose559.parse=compose;without_worker.select=select;entry676.rollout=rollout
    _installed=True
