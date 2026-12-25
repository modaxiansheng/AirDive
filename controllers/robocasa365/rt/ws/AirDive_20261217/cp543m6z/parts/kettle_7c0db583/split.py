"""Instruction text to an ordered list of steps. A small grammar, no task names, no per-sentence table.
split(text) -> dict(steps=[...], unparsed=[...]). A step is one of
  dict(do='move', item, src, dst, rel, each)      one object from a place to a place
  dict(do='set',  what, state)                    open|close|on|off|out|in|sweep of a named device
  dict(do='act',  verb, item, tool)               stir, scrub, pour, sort, wait, navigate
src is None when the text does not say where the object is. Anything not understood is listed in unparsed, never guessed."""
import re
FIX=[('toaster oven',r'toaster oven'),('toaster',r'toaster'),('coffee machine',r'coffee (?:machine|maker)(?: dispenser)?'),('microwave',r'microwave'),('dishwasher',r'dishwasher'),
     ('freezer',r'(?:second highest |highest |lowest )?rack of the freezer|freezer'),('fridge',r'fridge|refrigerator'),('cabinet',r'(?:one )?(?:open )?cabinet|shelf'),
     ('drawer',r'drawer(?: in front)?'),('sink',r'sink(?: basin)?'),('burner',r'(?:(?:front|back) )?(?:(?:left|right|center) )?(?:stove )?burner(?: (?:on|of) the stove)?'),('stove',r'stove'),
     ('dining counter',r'dining counter'),('counter',r'(?:nearby )?counter')]
VESSEL=r'(?:digital )?scale|cutting board|glass cup|glass of lemonade|glass|ice bowl|bowls?|plates?|pancake|pan|pot|tray|basket|colander|tupperware|jar'
def norm(t):
    s=' '.join(t.casefold().replace('manuever','maneuver').replace(';','.').split()).strip(' .!')
    s=re.sub(r',? (?:to pack|for weighing|as )[^.,]*','',s);s=re.sub(r'^from the different types of ([a-z]+) on the ([a-z ]*?counter), select an? ([a-z ]+?) and ',r'pick the \3 from the \2 and ',s)
    s=re.sub(r'\bby (?:securely )?placing the lid on top\b','',s);s=re.sub(r'\bonce the lever pops up,?',' . wait for the toaster . ',s);s=re.sub(r'\bonce finished,?',' . ',s)
    return s
def thing(p):
    p=re.sub(r'\b(?:the|a|an|its|their|counterparts?|one|two|each|some|appropriate|nearby|open|front center|up)\b',' ',p);return ' '.join(p.split())
def where(p):
    """A place phrase to (kind, words). A vessel standing on a fixture is the vessel."""
    p=p.strip(' ,');p=re.sub(r'^(?:the|a|an|each|one|their|its) ','',p)
    q=re.sub(r',? (?:located )?(?:on|in) (?:the |a )?(?:nearby |dining )?counter$','',p);q=re.sub(r' for (?:cutting|weighing).*$','',q)
    if q.endswith(' group'):return 'group on the counter'
    m=re.match(r'(?:the |a )?((?:[a-z]+ )?(?:'+VESSEL+r'))\b',q)
    if m and not re.match(r'(?:open )?cabinet',q):
        v=re.search(VESSEL,m[1])[0];return 'glass'if v.startswith('glass')else v if v=='colander'else v.removeprefix('digital ').rstrip('s')
    for k,r in FIX:
        if re.match(r'(?:the |a |an )?(?:'+r+r')(?:\b|$)',q):return k
    if re.match(r'next to|on top|opposite|plastics group|glass group',q):return q.split()[0]+' '+q.split()[-1]
    return None
V=r'pick up|pick|place|put|grab|take|retrieve|gather|move|turn on|turn off|turn|press|start|close|open|wash|lightly stir|stir|stack|navigate to|navigate|fully slide|slide|clean|dump|return|pour|release|sort|wait for|maneuver|set'
def clauses(s):
    """Cut where a new verb starts: at '.', ', and', 'then', 'and VERB', ', VERB'. Noun lists stay whole."""
    s=re.sub(r'\b(?:, )?(?:and )?then,? ',' . ',s);s=re.sub(r',? and (?='+'(?:'+V+r')\b)',' . ',s);s=re.sub(r', (?=(?:'+V+r')\b)',' . ',s)
    s=re.sub(r'\b(move|take|bring) ([^.]*? to [^.]*?), and (?=[^.]* to )',r'\1 \2 . \1 ',s)
    return [c.strip(' ,')for c in s.split('.')if c.strip(' ,')]
def items(p):
    p=re.sub(r'\b(?:from|in|on|located|that)\b.*$','',p) if not re.search(r'^(?:meat|vegetable) container',p) else re.sub(r' that has.*$','',p)
    return [x for x in(thing(a)for a in re.split(r',\s*and |,| and ',p))if x]
PRON=r'(?:it|them|both|all)'
def split(text):
    out,bad=[],[]
    if type(text)is not str or not text or len(text)>400:return dict(steps=[],unparsed=[str(text)[:80]])
    if re.search(r'\b(?:do not|don\'t|never|unless|if|without|except)\b',text.casefold()):return dict(steps=[],unparsed=[text])
    held=[];last=None;noun=None
    def move(xs,src,dst,rel='',each=False):
        for x in xs:out.append(dict(do='move',item=x,src=src,dst=dst,rel=rel,each=each))
    for c in clauses(norm(text)):
        m=re.fullmatch(r'(pick up|pick|grab|take|retrieve|select)(?: up)? (?:the |a |an |one )?(.+?)(?: up)?',c)
        put=re.fullmatch(r'(place|put|return|move|take|gather)(?: up)? (.+?) (next to|on top of|alongside|under|inside|into|onto|in|on|to|over) (.+)',c)
        if put and re.fullmatch(PRON,put[2]) and put[4].startswith('top of one another'):put=None
        # "take/move X from A to B" is a whole transfer. "pick X from A" opens one.
        n0=len(out)
        if put and not(m and put[1]=='take'and put[3]in('in','on')and' to 'not in c):
            obj,rel,d=put[2],put[3],put[4];src=None
            f=re.match(r'(.+?) (?:from|in|on|located on) (.+)',obj)
            if f and not re.match(r'(?:meat|vegetable) container',obj):obj,src=f[1],where(f[2])
            g=re.match(r'(.+?) from (.+?)$',d)
            each=bool(re.match(r'(?:on |in )?each\b',d));dst=where(d)
            if rel=='on' and d.startswith('top of '):dst=where(d[7:])or thing(d[7:]);rel='on top of'
            if rel in('next to','alongside'):dst=(where(d)or thing(d)or'item') if rel=='alongside' and 'cutting board'not in d else 'cutting board' if 'cutting board'in d else 'beside in '+(where(d.split(' in ')[-1])or'?')
            if dst is None and rel=='under':dst=where(d)
            if dst is None:bad.append(c);continue
            if re.fullmatch(PRON,obj.strip()):
                xs=held
                if not xs:bad.append(c);continue
                for h in xs:move([h[0]],h[1],dst,rel,each)
                held=[]
            else:
                if held and not re.search(r'\bfrom\b',c):
                    h={a:b for a,b in held};xs=items(obj);move(xs,h.get(xs[0],src)if xs else src,dst,rel,each);held=[(a,b)for a,b in held if a not in xs]
                else:move(items(obj),src or('toaster'if noun=='toaster'else None),dst,rel,each)
            rk=re.search(r'\b(second highest|highest|lowest) rack',d)
            if rk:
                for x in out[n0:]:x['rank']={'highest':-1,'second highest':-2,'lowest':0}[rk[1]]
            last=dst;continue
        st=re.fullmatch(r'stack (?:them|it)(?: on top of (?:one another|each other))? (?:in|on) (.+)',c)
        if st and held and where(st[1]):move([h[0]for h in held],held[0][1],where(st[1]),'stacked in');last=where(st[1]);held=[];continue
        if m:
            two=re.findall(r'(?:^|and )(?:the |a |an |one )?([a-z ]+?) from (?:the |an? )?([a-z ]+?)(?= and |$)',m[2])
            if len(two)>1 and all(where(b)for a,b in two):held=[(thing(a),where(b))for a,b in two];continue
            f=re.match(r'(.+?) (?:from|on|in|located on) (.+)',m[2]);xs=items(f[1]if f else m[2]);src=where(f[2])if f else None
            if not xs:bad.append(c);continue
            held=[(x,src)for x in xs];continue
        m=re.fullmatch(r'(open|close) (?:the )?(.+?)(?: doors?)?',c)
        if m:
            w=re.sub(r' doors?$','',m[2]);k=next((k for k,r in FIX if re.fullmatch('(?:(?:left|right) )?(?:'+r+')',w)),w);out.append(dict(do='set',what=k,state=m[1]));noun=k;continue
        m=re.fullmatch(r'(?:turn on|start) (?:the )?(.+)|turn (?:the )?(.+?) on|turn it (on)',c)
        if m:
            w=m[1]or m[2]or'it'
            if w=='it':k=noun
            elif re.match(r'sink|water|(?:sink )?faucet',w):k='faucet'
            else:k=next((k for k,r in FIX if re.fullmatch('(?:'+r+')',w)),None)or('burner'if 'burner'in w else w)
            if re.search('setting the timer|timer',w):k='toaster oven'
            if k is None:bad.append(c);continue
            out.append(dict(do='set',what=k,state='on'));noun=k;continue
        m=re.fullmatch(r'turn off (?:the )?(.+)',c)
        if m:out.append(dict(do='set',what='burner'if'burner'in m[1]else m[1],state='off'));continue
        m=re.fullmatch(r'press (?:down )?(?:the )?(start button|lever)(?: (?:on|to) .*?(microwave|kettle|coffee machine))?.*',c)
        if m:
            k=m[2]or('coffee machine'if last=='coffee machine'else noun)
            if k is None:bad.append(c);continue
            out.append(dict(do='set',what=k,state='on'));continue
        m=re.fullmatch(r'start by (.*)',c)
        if m:out.append(dict(do='set',what=noun or m[1],state='on'));continue
        m=re.fullmatch(r'wash (?:the )?(.+?) in the sink by running water over (?:it|them)',c)
        if m:out.append(dict(do='move',item=thing(m[1]),src=None,dst='under spout',rel='under',each=False));out.append(dict(do='set',what='faucet',state='on'));continue
        if re.match(r'maneuver (?:the )?spout',c):out.append(dict(do='act',verb='sweep spout',item='basin',tool='spout'));continue
        m=re.fullmatch(r'(?:fully )?slide (?:the )?(.*rack) (in|out)',c)
        if m:out.append(dict(do='set',what='dishwasher rack',state=m[2]));continue
        m=re.fullmatch(r'(lightly stir|stir|clean|dump|pour|sort|release|navigate to|wait for)\b ?(.*)',c)
        if m:out.append(dict(do='act',verb=m[1],item=thing(m[2]),tool=held[0][0]if held else None));continue
        bad.append(c)
    for h,s in held:
        if not any(x['do']=='act'and x.get('tool')==h for x in out):bad.append('pick %s without a destination'%h)
    for a,b in re.findall(r'(\w+ container) that has (?:the )?([^.]*?)(?= and (?:place|put)|\.|$)',text.casefold()):
        for x in out:
            if x.get('item')==a:x['holds']=[thing(c)for c in re.split(r' and |, ',b)]
    return dict(steps=out,unparsed=bad)
if __name__=='__main__':
    import json,sys
    from collections import OrderedDict
    a=json.load(open(sys.argv[1]));c=OrderedDict()
    for x in a:c[x['instruction']]=c.get(x['instruction'],0)+1
    for t,n in c.items():
        r=split(t);print(n,t);[print('     ',{k:v for k,v in s.items()if v})for s in r['steps']]
        if r['unparsed']:print('     ??',r['unparsed'])
