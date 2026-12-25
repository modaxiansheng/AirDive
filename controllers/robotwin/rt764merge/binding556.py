"""Isolate visual arguments from action clauses, retaining color conjunctions."""
import re
from airdive.language import roles
from airdive.planner import PlanningError
COLORS=r'(?:gold|golden|bronze|red|black|blue|orange|white|purple|yellow|brown|silver|pink|grey|gray|green|lime|tan|beige)'
def spans(text,noun):
    words=re.sub(r'[^a-z0-9 -]+',' , ',text.lower())
    words=re.sub(r'\s+',' ',words).strip()
    words=words.replace('side-to-side','side to side')
    words=re.sub(r'\bbottle the (?=(?:[\w-]+ ){0,3}bottle\b)','the ',words)
    words=re.sub(r'\bplasticbox\b','plastic box',words)
    words=re.sub(r'\b('+COLORS+r') and (?='+COLORS+r'\b)',r'\1 ~ ',words)
    words=re.sub(r'\bon (?:the )?(bottom|side|top)\b',r'on-\1',words)
    chunks=[]
    for m in re.finditer(r'\b'+noun+r'\b',words):
        prefix=words[:m.start()].strip()
        tokens=re.split(r'\b(?:both|grab|grabs|lift|pick|up|the|and|hold|take|catch|place|bring|deposit|then|for|move|another|use|to|of|other|repeat|arm|hand(?!-)|transfer|put|shake|with|reach|insert|a|an|into|in|inside|onto|on)\b|,',prefix)
        before=tokens[-1].strip()
        suffix=words[m.end():].strip()
        after=re.split(r',|\b(?:and|using|then|from|in|inside|on(?!-)|to|too|into|one|after|together|side(?!-)|separately|with the (?:right|left|other)|with one|at once|while|carefully|firmly|sequentially|shake|for)\b',suffix)[0].strip()
        if not re.match(r'^(?:with |holding |loaf\b|piece\b|block\b|body\b)',after):after=''
        piece=' '.join(v for v in (before,noun,after)if v).replace('~','and')
        if not re.fullmatch(r'[a-z0-9][a-z0-9 -]*',piece):raise PlanningError('malformed entity phrase')
        chunks.append(piece)
    return chunks

def requests(text,recipe):
    if recipe.op=='two_body_flank':return ()
    if recipe.op=='marked':
        import stamp
        spec=stamp.request(text)
        if not spec or spec!=(recipe.items[0],recipe.target,recipe.arms):raise PlanningError('conflicting figure')
        return ('grab the computer mouse' if spec[0]=='mouse' else 'grab the stamp seal',)
    if recipe.op=='bilift':
        import paired
        q=paired.request(text)
        if not q or recipe.items!=(q[0],):raise PlanningError('inconsistent paired request')
        return (q[1],)
    if recipe.op=='hinge':return ('grab the microwave door handle',)
    rows=[]
    target=None
    if recipe.op in ('deposit','place'):
        noun='box'if recipe.target=='plastic box'else recipe.target
        receivers=spans(text,noun)
        if len(set(receivers))!=1:raise PlanningError('unclear receiver')
        target=receivers[0]
    if recipe.op=='away':
        raw=re.sub(r'[^a-zA-Z0-9 -]',' ',text.lower())
        raw=re.sub(r'\s+',' ',raw).strip()
        src=re.search(r'\b(?:the |a )([a-z0-9- ]*?box(?: (?:holding playing cards|with cards))?)\b',raw)
        if not src or len(src[1].split())>7:raise PlanningError('missing box')
        obj=src[1]
        if not re.search(r'\bcards?\b|playingcards',obj):raise PlanningError('box category unclear')
        query='grab the '+obj
        if roles(query)!=('lift',['the '+obj]):raise PlanningError('split card case')
        return (query,)
    sources=[]
    for i,noun in enumerate(recipe.items):
        parts=spans(text,noun)
        if len(parts)!=recipe.items.count(noun):raise PlanningError('entity count uncertain')
        obj=parts[recipe.items[:i].count(noun)]
        if obj in sources:raise PlanningError('duplicate referent')
        sources.append(obj)
        if i:obj='remaining '+obj
        if target is not None:
            prep='on' if recipe.op=='place'else'in'
            query=f'pick up the {obj} and put it {prep} the {target}'
            expected=('pick',['the '+obj,'the '+target])
        else:
            query=f'grab the {obj}'
            expected=('lift',['the '+obj])
        if roles(query)!=expected:raise PlanningError('ambiguous action and entity split')
        rows.append(query)
    return tuple(rows)
