"""Policy input is one instruction string. No task key, images or target annotation."""
from time import perf_counter
import re

LEXICON = (
    'alphabet soup, tomato sauce, cream cheese, butter, chocolate pudding, milk, '
    'orange juice, bbq sauce, ketchup, salad dressing, basket, bowl, plate, '
    'mug, ramekin, cookie box, wine bottle, wine rack, stove, moka pot, pan, '
    'microwave, cabinet, drawer, table, caddy, book')
RULE = (
    'Simplify the command to one short imperative for a kitchen robot. '
    'Replace descriptions and synonyms with these names if applicable: '+LEXICON+'. '
    'Use put, push, open, close, turn on or turn off. Preserve every object, count, '
    'color, action order, source, spatial relation and destination. Keep "both" for pairs. '
    'Do not invent missing actions or objects. Return only the command.')

def simplify(instruction,request):
    text = ' '.join(instruction.split())
    assert 0<len(text)<1000 and '<|' not in text
    question = '<|im_start|>user\n'+RULE+'\nCommand: '+text+'<|im_end|>\n<|im_start|>assistant\n'
    data = dict(prompt=question, n_predict=64, temperature=0., seed=2026,
                cache_prompt=False, stop=['\n'],grammar='root ::= [a-zA-Z0-9 ,.-]+')
    start=perf_counter()
    response=request('/completion',data)
    elapsed=(perf_counter()-start)*1000
    timing=response['timings']
    assert timing['cache_n']==0 and timing['prompt_n']>0
    raw=response['content']
    line=' '.join(raw.lower().strip(' .').split())
    reason=None
    if response.get('truncated') or timing['predicted_n']>=64:reason='truncated'
    elif not re.fullmatch('[a-z0-9 ,.\\-]{3,320}',line):reason='invalid'
    elif not re.search(r'\b(put|push|open|close|turn|pick|place|move|switch|slide|insert)\b',line):reason='no predicate'
    elif re.search(r"\b(never|not|without|avoid|except|don't)\b",text.lower()):reason='negative'
    return dict(raw=raw,original=instruction,command=instruction if reason else line,reason=reason,
                request_ms=elapsed,timings=timing,model=response['model'])

