"""Experimental shared action sequences on observed RGB-D. No simulator identity or state."""
from dataclasses import dataclass, asdict
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from unittest.mock import patch
from hashlib import sha256
import re
import numpy as np
from airdive.geometry import choose_arm, crop
from airdive.planner import PlanningError, Stream
from scripts import motion_eval, tick_twin, twin_table as table, twin_eval as twin
import twin_F as control
import integrated
import binding556 as binding, surface559 as surface, sys, islands

@dataclass(frozen=True)
class Recipe:
    op: str
    items: tuple
    arms: tuple
    target: str=''
    separate: bool=False

def need(expr,reason):
    if not expr: raise PlanningError(reason)

def parse(text):
    from lateral_pair import eligible
    if eligible(text):return Recipe('two_body_flank',('bottle','bottle'),('left','right'),'hold',True)
    import stamp
    nonlevel=stamp.request(text)
    if nonlevel:
        noun,color,hands=nonlevel
        return Recipe('marked',(noun,),hands,color)
    import paired
    lift=paired.request(text)
    if lift:return Recipe('bilift',(lift[0],),('left','right'))
    import door
    hand=door.language(text)
    if hand:return Recipe('hinge',('handle',),()if hand=='free'else(hand,))
    extra=surface.parse(text,Recipe,control)
    if extra:return extra
    s=control._words(text)
    if (len(s)>320 or re.search(r'\b(not|no|without|except|never|either|instead|or|simultaneously|parallel)\b',s)):return
    arm=tuple(re.findall(r'\b(left|right) arm\b',s))
    if len(arm)==1 and 'other arm' in s:return
    if re.search(r'\b(?:stack|layer)\b',s) and not re.search(r'\b(row|apart|unstack|separate|below|under|bowl)\b',s):
        colors=r'(red|blue|green|orange|yellow|purple|cyan|pink) (?:block|cube)'
        mentioned=tuple(dict.fromkeys(re.findall(colors,s)))
        if len(mentioned)not in (2,3)or len(arm)not in (0,len(mentioned)):return
        if len(mentioned)==2 and control.intent(text) is not None:return
        edges=re.findall(colors+r' (?:over|above|on top of|on|onto) (?:the )?'+colors,s)
        by_lower={lower:upper for upper,lower in edges}
        if not edges:
            # A list plus a terminal clause leaves the lower levels unordered.
            # Use the listed lower levels only when the terminal also comes last.
            explicit=re.search(colors+r' on top$',s)
            if not explicit or explicit[1]!=mentioned[-1] or 'stack them'not in s:return
            order=mentioned
        else:
            roots=set(mentioned)-set(by_lower.values())
            if len(roots)!=1 or len(edges)!=len(mentioned)-1 or len(by_lower)!=len(edges):return
            order=(roots.pop(),)
            while order[-1] in by_lower:
                order+=by_lower.pop(order[-1]),
            if by_lower or set(order)!=set(mentioned)or len(order)!=len(mentioned):return
        if control.block_order(text)==order and not arm:return
        return Recipe('tower',order,tuple(arm[mentioned.index(c)]for c in order)if arm else ())
    if len(arm)>1:return
    if re.search(r'\bbottle\b',s)and (re.search(r'\bshake\b',s)or 'side to side'in s):
        if s.count('bottle')!=1 or re.search(r'\b(throw|flip|put|set|other|place|mouth|down|drop|pour)\b',s):return
        lateral=re.search(r'\b(side to side|sideways|horizontally|horizontal)\b',s)
        if lateral and 'vertical' in s:return
        return Recipe('oscillate',('bottle',),arm,'lateral'if lateral else 'vertical')
    if 'bottle' in s and (len(re.findall(r'\bbottle\b',s))>=2 or 'both bottles'in s):
        if arm or re.search(r'\b(put|place|move|transfer|drop|together|both hands|at once|repeat|pour|shake|dustbin|trash|three)\b',s):return
        if re.search(r'\b(grabs?|catch|lift|pick|hold|take)\b',s):
            return Recipe('pair',('bottle','bottle'),(),'hold',True)
    if re.search(r'\b(bread|loaf)\b',s)and ('breadbasket'in s or 'skillet'in s):
        noun='bread';receiver='breadbasket'if'breadbasket'in s else'skillet'
    elif re.search(r'\bcan\b',s) and re.search(r'\b(plasticbox|box)\b',s):
        noun='can';receiver='plastic box'
    else:return
    if re.search(r'\b(out of|pull(?! tab)|away|push|hand over|turn|tilt|flip|facing|rotate|upside)\b',s):return
    if not re.search(r'\b(pick|transfer|grab|lift|put|move|place|deposit|take)\b',s):return
    count=len(re.findall(r'\b'+noun+r'\b',s))
    if count not in (1,2)or (count==1 and re.search(r'\b(both|two|then|another|dual|repeat)\b',s)):return
    if 'dual arm'in s and arm:return
    return Recipe('deposit',(noun,)*count,arm,receiver,'dual arm'in s or 'utilize the arms'in s)

def bind_arm(obs,point,explicit):
    arm=explicit or choose_arm(obs,point[:2])
    other='left'if arm=='right'else'right'
    need(np.linalg.norm(obs.arms[arm].xyz-point)<.60,'outside arm reach preview')
    need(np.linalg.norm(obs.arms[other].xyz-point)>.115,'opposite arm too close')
    return arm

def tower_preview(obs,recipe):
    objects={}
    base,upper,level=control.next_blocks(obs,recipe.items,seen=objects)
    required=bool(re.search(r'\bcent(er|re)\b',obs.instruction.lower()))
    centre=base.xy
    if level==0:
        if len(recipe.items)==3:centre=control._both_arms_center(obs,base,upper,required)
        elif required:centre=control._centre(obs,base,upper)
    arms={}
    for c in recipe.items:
        obj=objects.get(c)
        if obj is None:continue
        explicit=recipe.arms[recipe.items.index(c)]if recipe.arms else None
        arm=bind_arm(obs,np.r_[obj.xy,obs.table_z+obj.height*.5],explicit)
        need(np.linalg.norm(obs.arms[arm].xyz[:2]-centre)<.55,'outside delivery reach preview')
        arms[c]=arm
    return dict(level=level,items=list(recipe.items),arms=arms,seen=len(arms),centre=centre.tolist()),objects

def tower(env,obs,planner,mode,max_plans,save_frame,recipe):
    # Keep the existing physical execution, only bind the supported relation and named hand.
    original=table.grasp
    old=control._stack
    def stage(current,servo,roles,anchor,detail,mode,future):
        preview,parts=tower_preview(current,recipe)
        detail['dependencies']=preview
        def bound(frame,role,src,dst,attempt=0):
            arm,point,yaw,gap=original(frame,role,src,dst,attempt)
            if recipe.arms and role=='block':
                near=[c for c,p in parts.items()if np.linalg.norm(p.xy-src.xy)<.012]
                need(len(near)==1,'ambiguous manual arm binding')
                arm=preview['arms'][near[0]]
            return arm,point,yaw,gap
        with patch.object(table,'grasp',bound):
            return old(current,servo,roles,anchor,detail,mode,future)
    def intent(text):
        return table.Intent('blocks','tower',f'put the {recipe.items[1]} block on the {recipe.items[0]} block')
    with patch.object(control,'intent',intent),patch.object(control,'block_order',lambda _ : recipe.items),patch.object(control,'_stack',stage):
        return control.rollout(env,obs,planner,mode,max_plans,save_frame)

def complete(p):
    x,y,u,v=p.box
    return min(x,y,1000-u,1000-v)>1

def candidate(p,noun):
    a,b=p.size
    if not complete(p)or p.points is None or len(p.points)<60:return False
    if noun=='bread':return .026<=a<=.078 and b<=.16 and .014<=p.height<=.088
    if noun=='can':return .036<=a<=.078 and b<1.55*a and .066<=p.height<=.175
    return .024<=a<=.074 and b<1.38*a and .082<=p.height<=.23 and p.height>1.55*b and np.linalg.norm(p.cap-p.xy)<.024

def receivers(parts):
    return [p for p in parts if complete(p)and .095<=p.size[0]<=.33 and p.size[1]<=.425 and .018<p.height<.215]

def choose(parts,box):
    need(bool(parts),'no compatible region')
    if box is None:
        need(len(parts)==1,'several compatible regions')
        return parts[0]
    scores=sorted([(twin.overlap(p.box,box),i)for i,p in enumerate(parts)],reverse=True)
    need(scores[0][0]>.22 and (len(scores)==1 or scores[0][0]>scores[1][0]+.12),'grounding uncertain')
    return parts[scores[0][1]]

def slot(obs,source,receiver,count,reserved=None):
    # Score only measured lower interior, never infer clearance from a depth hole.
    need(count in (1,2),'invalid slot count')
    pts=receiver.points
    R=np.array([[np.cos(receiver.yaw),np.sin(receiver.yaw)],[-np.sin(receiver.yaw),np.cos(receiver.yaw)]])
    diameter=float(np.linalg.norm(source.size))if max(source.size)>1.45*min(source.size)else float(max(source.size))
    radius=diameter/2+.01
    available=receiver.size[::-1]/2-radius
    need(np.all(available>.003),'receiver too small')
    half=0 if count==1 else max(radius+.004,available[0]*.65)
    need(half<=available[0],'insufficient separation')
    z=pts[:,2]-obs.table_z
    candidates=[]
    for s in ((0,)if count==1 else(-1,1)):
        xy=receiver.xy+s*half*R[0]
        if reserved is not None and np.linalg.norm(xy-reserved)<2*radius:continue
        radial=pts[:,:2]-xy
        near=np.linalg.norm(radial,axis=1)<radius*.91
        if near.sum()<24:continue
        heights=z[near]
        if np.quantile(heights,.94)>receiver.height-.013:continue
        if np.quantile(heights,.98)-np.quantile(heights,.1)>.016:continue
        visible=np.ptp(radial[near],axis=0)
        if min(visible)<radius*.95:continue
        candidates.append((np.linalg.norm(source.xy-xy),xy))
    need(bool(candidates),'no clear observed interior')
    return min(candidates,key=lambda q:q[0])[1]

def oscillation(obs,pose,source,direction):
    arm,high,yaw,pinch=pose
    start=high.copy()
    start[2]=obs.table_z+max(.145,pinch+.116)
    axis=obs.arms['right'].xyz-obs.arms['left'].xyz
    axis[2]=0.
    need(np.isfinite(axis).all()and np.linalg.norm(axis)>.23,'insufficient reference span')
    offset=np.array([0.,0.,.04])if direction=='vertical'else .045*axis/np.linalg.norm(axis)
    xyz,ok=crop(obs.camera,(0,0,1000,1000))
    pts=xyz[ok];z=pts[:,2]-obs.table_z
    need(len(pts)>80 and np.isfinite(pts).all(),'no registered depth')
    for p in (start,start-offset,start+offset):
        bind_arm(obs,p,arm)
        distance=np.linalg.norm(pts[:,:2]-p[:2],axis=1)
        outside=np.linalg.norm(pts[:,:2]-source.xy,axis=1)>max(source.size)*.6
        hazard=(distance<.08)&outside&(z>p[2]-obs.table_z-pinch-.025)
        need(hazard.sum()<3,'obstacle inside shake envelope')
    return [start]+[start+sign*offset for sign in (1,-1,1,-1,1,-1)]+[start]

def propose(obs,recipe,index=0,source_box=None,target_box=None,previous=None):
    noun=recipe.items[index]
    options=table.scene(obs,table.Intent(noun,None,''))
    arm=recipe.arms[0]if recipe.arms else None
    need(index==0 or (previous is not None and recipe.op in ('pair','deposit')),'missing first transfer')
    source_list=[p for p in options if candidate(p,noun)]
    if previous is not None:
        if recipe.op=='pair':
            source_list=[p for p in source_list if np.linalg.norm(p.xy-previous['source'])>.105]
        else:
            source_list=[p for p in source_list if np.linalg.norm(p.xy-previous['goal'])>.075]
    # Previous successful placement constrains all reconnected hypotheses.
    eligible=lambda p:previous is None or (
        np.linalg.norm(p.xy-previous['source'])>.105 if recipe.op=='pair' else
        np.linalg.norm(p.xy-previous['goal'])>.075)
    p=islands.source(sys.modules[__name__],obs,noun,source_box,source_list,
        lambda part:candidate(part,noun),eligible)
    hand,high,yaw,pinch=table.grasp(obs,noun,p,None)
    hand=bind_arm(obs,np.r_[p.xy,obs.table_z+pinch],arm)
    if recipe.separate and index:
        need(hand!=previous['arm'],'cannot reuse occupied arm')
    if recipe.op=='pair':
        need(abs(p.xy[0])>.075 and (p.xy[0]<0)==(hand=='left'),'ambiguous arm boundary')
    if recipe.op=='deposit'and recipe.separate:
        need((p.xy[0]<0)==(hand=='left'),'crossing arm reach')
    pose=(hand,high,yaw,pinch)
    goal,receiver,way=None,None,[]
    if recipe.op=='deposit':
        receiver=choose([q for q in receivers(options)if np.linalg.norm(q.xy-p.xy)>.12],target_box)
        if previous is not None:
            need(np.linalg.norm(receiver.xy-previous['receiver'])<.018,'unconfirmed receiver drift')
        goal=slot(obs,p,receiver,len(recipe.items),previous['goal']if previous is not None else None)
        bind_arm(obs,np.r_[goal,obs.table_z+receiver.height+pinch+.025],hand)
        # Confirm transfer height along the observed path before grasp.
        delta=goal-p.xy
        xyz,valid=crop(obs.camera,(0,0,1000,1000))
        pts=xyz[valid]
        proj=np.clip((pts[:,:2]-p.xy)@delta/max(float(delta@delta),1e-9),0.,1.)
        swept=np.linalg.norm(pts[:,:2]-p.xy-proj[:,None]*delta,axis=1)<max(.055,max(p.size)*.62)
        if np.any(swept):
            need(pts[swept,2].max()<obs.table_z+receiver.height+.029 or pts[swept,2].max()<obs.table_z+p.height+.01,'blocked transfer')
    elif recipe.op=='oscillate':
        way=oscillation(obs,pose,p,recipe.target)
    else:
        way=[high.copy()]
    evidence=dict(source=p.xy.tolist(),input_box=p.box,source_height=p.height,arm=hand,goal=goal.tolist()if goal is not None else None,
        receiver=receiver.xy.tolist()if receiver is not None else None,drops_at=receiver.height if receiver else None,
        grip=pinch,waypoints=[a.tolist()for a in way],clearance_z=float(high[2]))
    return evidence,p,pose

def confirm(servo,obs,src,pose,detail):
    arm,_,_,pinch=pose
    state=servo.env.proprio()[arm]
    expected=state.xyz[2]-pinch
    need(.05<state.opening<.96 and expected>obs.table_z+.045,'unverified closure or height')
    nxt=servo.env.observe()
    xyz,ok=crop(nxt.camera,(0,0,1000,1000))
    points=xyz[ok]
    radius=float(max(src.size))*.68
    valid=(np.linalg.norm(points[:,:2]-state.xyz[:2],axis=1)<radius)&(points[:,2]>expected-.006)&(points[:,2]<state.xyz[2]-.015)
    continued=(np.linalg.norm(points[:,:2]-src.xy,axis=1)<radius)&(points[:,2]<obs.table_z+min(.045,pinch))&(points[:,2]>obs.table_z+.006)
    detail.update(held_points=int(valid.sum()),base_points=int(continued.sum()))
    need(valid.sum()>=12 and continued.sum()<12,'no visual separation')
    return state.opening

def execute(frame,servo,recipe,detail,index,visual,previous):
    if recipe.op=='bilift':
        import paired
        return paired.execute(frame,servo,detail,visual.source)
    if recipe.op=='marked':
        import stamp
        return stamp.execute(frame,servo,detail,visual.source)
    if recipe.op=='hinge':
        import mechanism
        return mechanism.execute(frame,servo,detail,visual.source)
    if recipe.op in ('place','away'):
        info,p,pose=surface.select(frame,recipe,visual.source,visual.destination,sys.modules[__name__])
        detail.update(info)
        table.hover(servo,pose)
        if not servo.done:table.transfer(frame,servo,p,pose,np.asarray(info['goal']),info['height'],clear_extra=p.height)
        return info
    info,p,pose=propose(frame,recipe,index,visual.source,visual.destination,previous)
    detail.update(info)
    arm,high,yaw,pinch=pose
    table.hover(servo,pose)
    if servo.done:return
    if recipe.op=='deposit':
        table.transfer(frame,servo,p,pose,np.asarray(info['goal']),info['drops_at'],clear_extra=p.height)
        if not servo.done:
            need(servo.env.proprio()[arm].opening>.5,'failed release')
            table.hover(servo,pose)
    else:
        contact=np.r_[high[:2],frame.table_z+pinch]
        servo.move(arm,contact,1.,yaw,'lower',tolerance=.004)
        servo.move(arm,contact,0.,yaw,'grasp',dwell=3)
        if servo.done:return
        servo.move(arm,info['waypoints'][0],0.,yaw,'lift')
        if servo.done:return
        opening=confirm(servo,frame,p,pose,detail)
        for xyz in info['waypoints'][1:]:
            if servo.done:return
            now=servo.env.proprio()[arm]
            need(abs(now.opening-opening)<.16 and now.opening>.05,'possible grip loss')
            servo.move(arm,xyz,0.,yaw,'oscillate')
    return info

def sequence(env,obs,planner,mode,max_plans,save_frame,recipe):
    tracked=motion_eval.Measured(env,obs.arms)
    servo=twin.Feedback(tracked)
    plans=[];prev=None
    need(len(recipe.items)<=max_plans,'insufficient plan budget')
    for i,noun in enumerate(recipe.items):
        if servo.done:break
        if i:obs=env.observe()
        if save_frame:save_frame(i,obs)
        entry=dict(instruction=obs.instruction,at_step=env.steps)
        trace=Stream()
        try:
            query=binding.requests(obs.instruction,recipe)[i]
            entry['query']=query
            import prepare
            with prepare.preview(obs,recipe,sys.modules[__name__],entry)as commit:
                visual=twin.ground(planner,obs,query,trace)
                need(visual is not None and visual.source is not None,'no model grounding')
                if recipe.op in ('place','deposit'):need(visual.destination is not None,'no receiver grounding')
                commit()
                try:
                    prev=execute(obs,servo,recipe,entry,i,visual,prev)
                except PlanningError as first_error:
                    # Never retry after a partial actuation. Keep original calls in the trace.
                    if (recipe.op!='away' or i or env.steps or servo.log or servo.done or max_plans<2 or
                            str(first_error) not in ('grounding uncertain','no compatible region')):
                        raise
                    import case_request
                    extra={}
                    try:
                        predicted=case_request.propose(obs,visual,str(first_error),sys.modules[__name__],
                            surface,planner,plans_left=max_plans-1,steps=env.steps,deadline=tracked.start+4.65,record=extra)
                    finally:
                        if extra:
                            entry['rejected']=str(first_error)
                            entry.update(asdict(trace));entry['start_ms']=1000*(entry.pop('started')-tracked.start)
                            plans.append(entry)
                            diag=extra.pop('trace')
                            entry=dict(instruction=obs.instruction,query=extra['query'],at_step=env.steps,local_crop=extra)
                            trace=Stream(**diag)
                    need(not env.steps and not servo.log and not servo.done,'movement during crop')
                    info,p,pose=predicted
                    entry.update(info)
                    table.hover(servo,pose)
                    if not servo.done:table.transfer(obs,servo,p,pose,np.asarray(info['goal']),info['height'],clear_extra=p.height)
                    prev=info
        except PlanningError as ex:
            entry['rejected']=str(ex);break
        finally:
            entry.update(asdict(trace));entry['start_ms']=1000*(entry.pop('started')-tracked.start)
            plans.append(entry)
    return dict(result=env.result(),steps=env.steps,budget=env.max_steps,seconds=perf_counter()-tracked.start,
        first_motion_ms=tracked.measurement['ms']if tracked.measurement else None,motion=tracked.measurement,
        first_move_ms=servo.log[0]['start_ms']if servo.log else None,moves=servo.log,plans=plans,
        terminal_hand_openings={k:float(v.opening) for k,v in env.proprio().items()},
        recovery_route=recipe.op,measurement_sha=sha256(Path(motion_eval.__file__).read_bytes()).hexdigest())

def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    recipe=parse(obs.instruction)
    if recipe and recipe.op=='two_body_flank':
        import bilateral
        out=bilateral.rollout(env,obs,planner,mode,max_plans,save_frame)
        out.update(recipe549=asdict(recipe),island_sha=sha256(Path(islands.__file__).read_bytes()).hexdigest(),surface_sha=sha256(Path(surface.__file__).read_bytes()).hexdigest(),binding_sha=sha256(Path(binding.__file__).read_bytes()).hexdigest(),compose_sha=sha256(Path(__file__).read_bytes()).hexdigest())
        return out
    if recipe is None:return integrated.rollout(env,obs,planner,mode,max_plans,save_frame)
    if recipe.op=='tower':
        out=tower(env,obs,planner,mode,max_plans,save_frame,recipe)
    else:
        ticks=tick_twin.Ticks()
        with ticks.measure():
            out=sequence(env,obs,planner,mode,max_plans,save_frame,recipe)
        out=ticks.attach(out)
    out.update(island_sha=sha256(Path(islands.__file__).read_bytes()).hexdigest(),surface_sha=sha256(Path(surface.__file__).read_bytes()).hexdigest(),binding_sha=sha256(Path(binding.__file__).read_bytes()).hexdigest(),recipe549=asdict(recipe),compose_sha=sha256(Path(__file__).read_bytes()).hexdigest())
    return out
