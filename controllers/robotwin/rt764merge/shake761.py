"""rt630 inside the merged program: the lying-bottle shake for "side to side" instructions.
proposal630.select reads the sentence only. Three-block towers already take the entry559 path that rt630 introduced,
so they need no patch here.
Added to rt630: for every other bottle shake the same lying-bottle grasp is a second choice. It is tried only when the
normal route has refused without sending a single command and exactly one lying bottle is measured in the image."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import os
# proposal630 -> horizontal -> reach620 -> verify reads RTROOT at import. The worker passes ROBOTWIN_ROOT only, so set it here,
# before any function of this module or of reach761 can load that chain. rt761reach set it one line too late.
if 'RTROOT'not in os.environ:os.environ['RTROOT']=os.environ['ROBOTWIN_ROOT']
_geometry=None
def geometry():
    """One load per process. entry.py calls it before the episode, so the policy clock is not flattered by it."""
    global _geometry
    if _geometry is None:
        import proposal630
        _geometry=proposal630.prepare()
    return _geometry
def select(text):
    import proposal630,compose559
    from airdive.planner import PlanningError
    kind=proposal630.select(text)
    if kind!='unchanged':return kind
    try:q=compose559.parse(text)
    except PlanningError:return 'unchanged'
    return 'other_shake'if q is not None and q.op=='oscillate'and q.items==('bottle',)else'unchanged'
def second(geom,used):
    """compose559.execute with the lying-bottle grasp behind it. Appends to used when that grasp is really tried."""
    import compose559 as c,horizontal,isolate
    from airdive.planner import PlanningError
    default=c.execute
    def execute(obs,servo,recipe,detail,index,visual,previous):
        try:return default(obs,servo,recipe,detail,index,visual,previous)
        except PlanningError as refusal:
            if servo.log or servo.done or index or previous is not None or recipe.op!='oscillate'or recipe.items!=('bottle',):raise
            found=isolate.bodies(obs,visual.source)
            if len(found)!=1:raise
            detail['refused_first']=str(refusal);used.append(index)
            return horizontal.candidate(geom,obs,servo,found[0],recipe,detail)
    return patch.object(c,'execute',execute)
def wrap(base):
    def wrapped(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
        kind=select(obs.instruction)
        if kind not in('lateral_shake','other_shake'):return base(env,obs,planner,mode,max_plans,save_frame)
        import horizontal
        used=[]
        with horizontal.hook(geometry())if kind=='lateral_shake'else second(geometry(),used):out=base(env,obs,planner,mode,max_plans,save_frame)
        out['shake630']=dict(selection=kind,used=kind=='lateral_shake'or bool(used),horizontal=sha256(Path(horizontal.__file__).read_bytes()).hexdigest())
        return out
    return wrapped
