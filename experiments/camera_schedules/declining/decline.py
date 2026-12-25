"""Ablation switch: what happens when an acceptance test FAILS. Nothing else changes. Read once from AIRDIVE_ABLATE.
''  off, version 545 as it is: every function here returns its input or False
V   vetoes (class c) are computed but no longer stop a skill
C   V, and a skill whose instruction matches but whose target is missing takes the most similar candidate (class b)
D   as C, but only in code that 545 added to 543 (inside `new()`); the skills of 543 keep their right to decline
E   all tests work, but the skills added by 545 are asked BEFORE those of 543 (order control)
F   E and D together: added skills are asked first and may not decline
c d f  the same three arms under the rule of AGREED.md: a missing target is NOT replaced, the skill declines as before. Only vetoes are
    ignored, and where the code already ranks several candidates but refuses because the lead is small, the first one is taken
"Most similar" = the depth component whose height, short and long side violate the bounds of the original test least.
If there is no component at all, the skill still declines and the next one is asked. Instruction matching is never touched."""
import os
from contextlib import contextmanager
import numpy as np,cv2
ARM=os.environ.get('AIRDIVE_ABLATE','');assert ARM in('','V','C','D','E','F','c','d','f'),ARM
inside=[0];log=[]
def b():return ARM in('C','c')or ARM in('D','F','d','f')and inside[0]>0      # a target may be chosen although the test for it failed
def near():return b()and ARM.isupper()                                       # ... even one that passed no test
def c():return ARM=='V'or b()
def first():return ARM in('E','F','f')
def lead(test,site):
    """A ranked choice refused because the lead is small. Ignored in the lower-case arms only."""
    if test and b()and not near():log.append(('small lead',site));return False
    return test
def fail(test,site):
    """`if fail(TEST,site):return False` : TEST is the original failing condition of a veto."""
    if test and c():log.append(('veto',site));return False
    return test
@contextmanager
def new():
    inside[0]+=1
    try:yield
    finally:inside[0]-=1
# height band searched, short side, long side in metres, all copied from the original tests (file:line of the 545 controller)
GATE=dict(bowl=((.036,.34),(.086,.14),(.086,.14)),          # airdive_v3/bowls.py:39 (radius 43-70 mm), :55
    plate=((.002,.021),(.096,.16),(.096,.16)),              # airdive_v3/bowls.py:58,:64
    stove=((.025,.033),(.075,.16),(.075,.16)),              # airdive_v3/bowls.py:91
    cabinet=((.20,.24),(.13,.40),(.13,.40)),                # airdive_v3/bowls.py:92
    bottle=((.055,.28),(.010,.065),(.025,.065)),            # airdive_transfer/fixtures.py:33
    packet=((.009,.035),(.025,.055),(.052,.105)),           # airdive_v3/fixtures.py:208
    rack=((.20,.38),(.08,.18),(.21,.36)),                   # airdive_v3/fixtures.py:218
    knob=((.032,.075),(.011,.040),(.045,.115)),             # airdive_v3/fixtures.py:46
    bar=((.020,.24),(.006,.045),(.060,.110)))               # airdive_v3/fixtures.py:107
def over(x,lo,hi):return max(0.,(lo-x)/(hi-lo),(x-hi)/(hi-lo))
def rank(found,need,short,long,site):
    """`found`: objects with .size, best first."""
    if not near():return[]
    q=sorted(found,key=lambda o:over(min(o.size),*short)+over(max(o.size),*long))[:need]
    if len(q)==need:log.append(('nearest',site));return q
    return[]
def nearest(obs,kind,site,need=1,world=True):
    """Centres (x, y, height of the top) of the most similar depth components, in the form the skill expects."""
    if not near():return[]
    from airdive_v3 import fixtures
    xyz,_=fixtures._scene(obs);(lo,hi),short,long=GATE[kind];out=[]
    for p,m,d in fixtures._parts(xyz,(xyz[...,2]>lo)&(xyz[...,2]<hi)&(abs(xyz[...,0])<.5)&(abs(xyz[...,1])<.5),20):
        a,e=sorted(d[:2]);out.append((over(a,*short)+over(e,*long),-len(p),np.r_[m[:2],np.quantile(p[:,2],.98)+(obs.table_z if world else 0.)]))
    out.sort(key=lambda t:t[:2])
    if len(out)<need:return[]
    log.append(('nearest '+kind,site));return[t[2]for t in out[:need]]
@contextmanager
def installed(audit):
    """Installed before fix545, so that every record says which arm produced it and which declines were overridden."""
    audit.update(arm=ARM or'off',overridden=log);log.clear();inside[0]=0
    yield
