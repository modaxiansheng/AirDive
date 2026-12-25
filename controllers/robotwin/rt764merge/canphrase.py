"""Scoped grammar for one transfer. Freezes the original model prompt."""
import re
from contextlib import contextmanager
from unittest.mock import patch
import carry
import twin_F
from scripts import twin_table as table

def parse(text,original):
    spec=original(text)
    if spec:return spec
    lower=' '.join(text.lower().strip(' .!?').split())
    label=table.intent(text)
    if label is None or (label.source,label.receiver)!=('can','pot'):return
    if len(re.findall(r'\bcan\b',lower))!=1 or len(re.findall(r'\b(?:kitchen)?pot\b',lower))!=1:return
    if re.search(r'\b(?:not|then|or|except|never|without|avoid|leave|ignore|first|before|instead|don.t|afterwards|them|another|two cans)\b',lower):return
    if re.fullmatch(r'(?:set|place|put) [a-z -]+ after (?:picking it up|lifting it)',lower):
        literal=lower.rsplit(' after ',1)[0]
    else:
        m=re.fullmatch(r'bring ([a-z -]+) over and (?:set|put|place) it ((?:near|beside|next to) [a-z -]+)',lower)
        if not m:return
        literal='place '+m.group(1)+' '+m.group(2)
    if ' and 'in literal or re.search(r'\b(?:lift|open|press|pick|push|tilt|grasp|close|transfer|pull|turn|stack|swap|rotate|handoff)\b',literal):return
    q=original(literal)
    if not carry.relevant(q):return
    return q

@contextmanager
def install(text,audit):
    original=twin_F.parse472
    spec=parse(text,original)
    if not carry.relevant(spec):
        yield
        return
    def plan(s):return parse(s,original)
    audit.append({'type':'can_relation','spec':spec,'normalized':not bool(original(text))})
    with patch.object(twin_F,'parse472',plan),carry.activate(text,audit):yield
