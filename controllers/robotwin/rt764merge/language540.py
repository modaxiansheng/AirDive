"""Single-source upright requests and two-entity tool commands. No episode metadata."""
import re
from dataclasses import dataclass
@dataclass(frozen=True)
class Request:
    operation: str
    source: str
    arm: str|None
    target: str|None=None
def parse(text):
    if not isinstance(text,str):return
    s=' '.join(re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*',text.lower()))
    if re.search(r'\b(?:not|never|avoid|without|instead|or|both|second|two|other|neither|nor|except|into|onto|put|place|drop|throw|while|simultaneously|swap|beside|between|leftmost|rightmost|near)\b',s):return
    arms=re.findall(r'\b(left|right) arm\b',s)
    if len(arms)>1:return
    arm=next(iter(arms),None)
    s=re.sub(r'^(?:use (?:the |your )?(?:left|right) arm to |using (?:the |your )?(?:left|right) arm |please )','',s)
    s=' '.join(re.sub(r'\b(?:with|using) (?:the |your )?(?:left|right|correct) arm\b','',s).split())
    lead=re.fullmatch(r'(?:pick up|pick|raise|lift|grab|grasp|catch) (.+)',s)
    if not lead:return
    v=lead[1]
    hit=re.fullmatch(r'(.+?) (?:and |then )?(?:use it on|strike|beat|hit|tap|strike with it) (?:the )?(.+)',v)
    if hit and re.search(r'\b(?:hammer|mallet)\b',hit[1])and re.search(r'\b(?:peg|block|nail)\b',hit[2]):
        if re.search(r'\b(?:and|then|use|to|also|other|hold)\b',hit[1]+' '+hit[2]):return
        return Request('tool_strike',hit[1],arm,hit[2])
    if not re.search(r'\b(?:upright|head-up|head up)\b',v):return
    v=re.sub(r' and hold(?: it)?(?: upright| head-up| head up)$','',v)
    v=re.sub(r'\b(?:in an upright position|upright|head-up|head up)\b','',v)
    v=re.sub(r' (?:from|on) (?:the )?table$','',' '.join(v.split()))
    if not re.fullmatch(r'(?:[a-z0-9-]+ ){0,5}bottle',v):return
    if re.search(r'\b(?:turn|rotate|move|it|them|over|to|and|then|around|past|of|theirs|under|above|in|other|drop|hold|only|side|on)\b',v):return
    return Request('upright',v,arm)
