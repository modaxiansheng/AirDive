"""Instruction text to one transfer. No task names. Anything not understood is refused."""
import re
N=r'(?:the |a |an )?([a-z][a-z\- ]*?)'
SRC={'counter':'counter','plate':'plate','sink':'sink','drawer':'drawer','toaster':'toaster','cabinet':'cabinet','pan':'pan','bowl':'bowl','stove':'pan'}
def place(s):
    s=re.sub(r'\b(the|a|an|open|located|nearby|front)\b',' ',s);s=' '.join(s.split())
    s=re.sub(r' (on|of) (dining )?counter$','',s)
    for k in('pan','plate','bowl','cutting board','tray','cabinet','sink','counter'):
        if re.fullmatch(r'(dining )?'+k,s):return k
    return None
def parse(text):
    if type(text)is not str or len(text)>220:return None
    s=' '.join(text.casefold().split()).strip(' .!')
    if re.search(r'\b(then|not|unless|if|without|before|after)\b',s) or '. 'in s:return None
    m=re.fullmatch(r'(?:place|put) the toasted (?:item|bread) (on|onto|in) (.+)',s)
    if m:
        d=place(m[2]);return d and dict(item='toasted item',source='toaster',relation='on',destination=d)
    m=re.fullmatch(r'pick (?:up )?'+N+r' (?:from|on|in) (?:the |a )?([a-z]+) and (?:place|put) it (in|on|onto|into|inside) (.+)',s)
    if not m or m[2]not in SRC or not m[1].strip() or re.search(r'\b(and|or|both|all|it)\b',m[1]):return None
    d=place(m[4])
    return d and dict(item=m[1].strip(),source=SRC[m[2]],relation=m[3],destination=d)
