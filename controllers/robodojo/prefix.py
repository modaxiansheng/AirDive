"""Record the passive prefix of a native session. Match only a commanded joint and its corresponding feedback."""
import math

SIDES=('left','right')
def require(ok,reason):
    if not ok:raise ValueError(reason)
def scalar(x):
    require(type(x)in (float,int) and math.isfinite(x),'non-numeric sensor or time')
    return x
def q(v):
    require(type(v)is list and len(v)==6,'six joints expected')
    return list(map(scalar,v))
def aperture(x):
    require(0<=scalar(x)<=1,'opening outside normal range')
    return x
def check_prefix(d):
    """Cross-check the measured first motion using raw positions and logged encoders, never rescore an episode."""
    prefix=d['motion_prefix']
    initial=prefix['initial']
    angles={s:q(initial[s])for s in SIDES}
    records=d['openings']['records']
    rows=prefix['steps']
    require(type(d['steps'])is int and len(records)==d['steps']+1,'step count')
    require(type(rows)is list and len(rows)<=d['steps'],'unknown step')
    require(type(records[0]['step'])is int and records[0]['step']==0,'initial encoder')
    start={s:(aperture(records[0][s]['native_target']),aperture(records[0][s]['measured'])) for s in SIDES}
    previous=0.0
    target=event=None
    for i,r in enumerate(rows,1):
        require(event is None,'data after first response')
        require(type(r['step'])is int and r['step']==i==records[i]['step'],'noncontiguous prefix')
        at=scalar(r['command_ms']);observed=scalar(r['feedback_ms'])
        require(previous<=at<=observed<=1000*scalar(d['elapsed_s']),'clock order')
        previous=observed
        cmd=r['command'];observation=r['observed']
        for s in SIDES:
            command=q(cmd[s+'_arm_joint_state'])
            opening=cmd[s+'_ee_joint_state']
            require(type(opening)is list and len(opening)==1,'gripper shape')
            desired=abs(aperture(opening[0])-start[s][0])
            actual=abs(aperture(records[i][s]['measured'])-start[s][1])
            requested=[abs(x-y)for x,y in zip(command,angles[s])]
            measured=[abs(x-y)for x,y in zip(q(observation[s]),angles[s])]
            if target is None and (max(requested)>=.001 or desired>=.01):
                target=(at,cmd)
            matches=[j for j,(a,b) in enumerate(zip(requested,measured)) if a>=.001 and b>=.001]
            if event is None and (matches or (desired>=.01 and actual>=.01)):
                event=(observed,dict(step=i,side=s,delta=measured,gripper=actual),matches)
    require(len(rows)==(event[1]['step'] if event else d['steps']),'missing response evidence')
    require((d['nonhold_ms'],d['first_target'])==(target or (None,None)),'first target mismatch')
    require((d['motion_ms'],d['first_feedback'])==((event[0],event[1]) if event else (None,None)),'first response mismatch')
    # If a straight-line plan is rejected it consumes no steps. Keep its actual start
    # angles anyway so the IK seed need never be reconstructed from rounded TCP data.
    records=d['joint_boundaries']
    end=0;expected=[0]
    for call in d['ledger']:
        n=call['env_steps'] or 0
        require(type(n)is int and n>=0,'invalid step count')
        end+=n
        if n:expected.append(end)
    require(end==d['steps'] and len(records)==len(expected),'motion boundary count')
    for k,entry in zip(expected,records):
        require(type(entry['step'])is int and entry['step']==k,'motion boundary index')
        obs={s:q(entry['observed'][s])for s in SIDES}
        if k<=len(rows):require(obs==(rows[k-1]['observed'] if k else initial),'inconsistent boundary')
    return dict(verified_steps=len(rows),matched_joints=event[2] if event else None,
                channel=('arm' if event[2] else 'gripper') if event else None)

# These lines are injected after the existing feedback clock, never before the action it times.
INIT="""    motion_prefix = dict(initial={s:initial_q[s].tolist() for s in initial_q},steps=[])
    position_samples=[motion_prefix['initial']]
"""
COLLECT="""        received = {s:list(map(float,after['state'][s+'_arm_joint_state'])) for s in initial_q}
        position_samples.append(received)
        if obs_times['motion_ms'] is None or obs_times['first_feedback']['step'] == adapter.steps:
            sent = {s+key:list(map(float,cmd[s+key])) for s in initial_q for key in ('_arm_joint_state','_ee_joint_state')}
            motion_prefix['steps'].append(dict(step=adapter.steps,command_ms=at,feedback_ms=observed,
                                                command=sent,observed=received))
"""
STAMP="""    summary['motion_prefix']=motion_prefix
    boundaries=[dict(step=0,observed=position_samples[0])]
    motion_end=0
    for record in summary['ledger']:
        if record['env_steps']:
            motion_end+=record['env_steps']
            boundaries.append(dict(step=motion_end,observed=position_samples[motion_end]))
    summary['joint_boundaries']=boundaries
"""
def instrument(source):
    original=source
    a='    original=session.env.step_joint\n'
    b='        return after\n    session.env.step_joint=measured\n'
    c='    summary.update(**obs_times,\n'
    for needle in (a,b,c):require(source.count(needle)==1,'incompatible observer')
    # Keep the first matching step. Subsequent steps may never extend the prefix.
    code=COLLECT
    stamp=STAMP
    s=source.replace(a,INIT+a).replace(b,code+b).replace(c,stamp+c)
    require(s.replace(INIT,'').replace(code,'').replace(stamp,'')==original,'unexpected policy modification')
    compile(s,'client_fixed.py','exec')
    return s
