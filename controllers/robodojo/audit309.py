import hashlib,json,math
ADAPTER='d4fa96a5db9ab233b1d4ba263cbc0d908d9edfc4bedee3f8deadcf3288e4c377'
def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(raw): return hashlib.sha256(raw).hexdigest()
def finite(x): return type(x) in (int,float) and math.isfinite(x)
def pos(x): return finite(x) and x>=0
def canonical(x): return json.dumps(x,sort_keys=True,allow_nan=False)
def read_unique(raw):
    def unique(pairs):
        check(len(dict(pairs))==len(pairs),'重复字段')
        return dict(pairs)
    return json.loads(raw,object_pairs_hook=unique)
def movement(d):
    steps=d['steps']; log=d['ledger']; samples=d['openings']['records']; sec=d['elapsed_s']
    check(type(steps) is int and 0<=steps<=d['row']['max_steps'] and len(samples)==steps+1,'环境步数或采样数不符')
    check(pos(sec) and pos(d['reset_s']) and pos(d['at']),'时钟异常')
    for k,s in enumerate(samples):
        check(type(s['step']) is int and s['step']==k,'非连续夹爪采样')
        for side in ('left','right'):
            enc=s[side]
            check(all(pos(enc[v]) and enc[v]<=1 for v in ('measured','native_target')),'夹爪读数越界')
            check(abs(enc['measured']-enc['native_target']-enc['measured_minus_target'])<1e-5,'夹爪差值异常')
    dispatch,target,motion=d['first_joint_dispatch_ms'],d['nonhold_ms'],d['motion_ms']
    fb=d['first_feedback']; cmd=d['first_target']
    check((dispatch is None)==(steps==0) and (target is None)==(cmd is None) and (motion is None)==(fb is None),'动作时钟缺失')
    check(target is None or dispatch is not None,'缺少首指令')
    check(motion is None or target is not None,'无目标却记录首动')
    timings=[x for x in (dispatch,target,motion) if x is not None]
    check(all(pos(x) and x<=sec*1000 for x in timings) and timings==sorted(timings),'计时顺序异常')
    if cmd is not None:
        for side in ('left','right'):
            a,g=cmd[side+'_arm_joint_state'],cmd[side+'_ee_joint_state']
            check(len(a)==6 and len(g)==1 and all(finite(x) for x in [*a,*g]),'首个变化目标缺字段')
    event=None
    if fb is not None:
        side,k=fb['side'],fb['step']
        check(side in ('left','right') and type(k) is int and 1<=k<=steps,'无效反馈步或手臂')
        delta,g=fb['delta'],fb['gripper']
        check(len(delta)==6 and all(pos(v) for v in delta) and pos(g),'关节反馈无效')
        check(abs(abs(samples[k][side]['measured']-samples[0][side]['measured'])-g)<1e-5,'反馈与夹爪编码器不符')
        changed=abs(samples[k][side]['native_target']-samples[0][side]['native_target'])
        check(max(delta)>=.001 or (g>=.01 and changed>=.01-1e-6),'未达到首动阈值')
        event=k
    end=0; costs=[]; action=None; first=None
    for k,record in enumerate(log):
        n=record['env_steps']
        check(type(record['index']) is int and record['index']==k and pos(record['elapsed_s']),'工具序列或耗时异常')
        check(n is None or (type(n) is int and n>=0),'工具步数非法')
        if n:
            check(record['stateful'] is True,'只读工具产生动作')
            if first is None:first=k
            if event is not None and end<event<=end+n:action=k
            end+=n
        costs.append(record['elapsed_s'])
    check(end==steps and math.fsum(costs)<=sec+1e-5,'动作账本与终局不符')
    for k,t in [(first,dispatch),(action,motion)]:
        if t is None:continue
        check(k is not None and math.fsum(costs[:k])-1e-5<=t/1000<=sec-math.fsum(costs[k+1:])+1e-5,'反馈或发令时间不在工具调用内')
    return dict(dispatch_ms=dispatch,nonhold_ms=target,motion_ms=motion,under5=motion is not None and motion<5000,
                motion_step=event,motion_side=fb['side'] if fb else None,motion_tool=log[action]['tool'] if action is not None else None)
