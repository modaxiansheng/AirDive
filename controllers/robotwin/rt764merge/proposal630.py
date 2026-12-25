"""Shared controls with narrow language dispatch. No scene metadata."""
from pathlib import Path
from hashlib import sha256
from airdive.planner import PlanningError
import integrated,entry559,compose559,horizontal,reach620,literal
def prepare():return reach620.Geometry()
def select(text):
    try:q=compose559.parse(text)
    except PlanningError:return 'unchanged'
    if q is not None:
        if q.op=='oscillate' and q.items==('bottle',)and q.target=='lateral':return 'lateral_shake'
        if q.op=='tower'and len(q.items)==3:return 'triple'
    return 'unchanged'
def rollout(env,obs,planner,prepared,*args,**kw):
    selected=select(obs.instruction)
    if selected=='unchanged':return integrated.rollout(env,obs,planner,*args,**kw)
    with horizontal.hook(prepared):
        q=entry559.rollout(env,obs,planner,*args,**kw)
    q['diagnostic630']=dict(selection=selected,recipe=q['recipe549'],island=q['island_sha'],
        strict=q['strict_sha'],composed=q['compose_sha'],binding=q['binding_sha'])
    q['dev_sha']=sha256(Path(__file__).read_bytes()).hexdigest()
    return q
