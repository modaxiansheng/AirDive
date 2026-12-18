"""Compare complete matched live runs. All times include waiting and simulator feedback."""
import json
import math
from hashlib import sha256
import struct

COLUMNS=['step','native_start_ms','feedback_ms','x_m','y_m','z_m','delta_mm','net_mm','path_mm','first_target_gain_mm','phase']

def require(ok,label):
    if not ok:
        raise ValueError(label)

def close(a,b,tol=1e-6):
    return a is b or (a is not None and b is not None and abs(a-b)<tol)

def check_ready(r):
    """Validate the dispatch and clock boundaries of the optional ready mode."""
    require(r['ready_only'] is True and r['holds'] == 0, 'unexpected-hold')
    require(r.get('mode', 'ready') in ('ready', 'reuse-ready'), 'mode-mismatch')
    wait = r['post_control_wait_ms']
    require(wait >= 0 and close(r['control_end_ms'] + wait, r['policy_s'] * 1000), 'response-tail')
    require(0 <= r['request_start_ms'] <= r['model_ready_ms'] <= r['policy_s'] * 1000, 'model-clock')
    decision = r['decision']
    used = decision == 'ranked'
    require(r['model_used_for_dispatch'] is used and (r['model'] is not None) == used
            and (r['shadow_model'] is None) == used, 'rank-assignment')
    order = r['dispatch_order']
    if decision in ('unique_rgbd_rule', 'no_dispatch'):
        require(order is None, 'unexpected-order')
        return
    require(decision in ('ranked', 'fixed_pending'), 'decision')
    require(0 <= r['decision_ms'] <= r['control_end_ms'], 'dispatch-clock')
    names = dict(zip("ABCD", ("groceries", "bowls", "fixtures", "compound")))
    expected = list(names.values())
    if used:
        scores = r['model']['scores']
        require(set(scores) == set(names) and r['decision_ms'] >= r['model_ready_ms'], 'early-ranking')
        expected = [names[k] for k in sorted(scores, key=scores.get, reverse=True)]
    require(order == expected, 'skill-order')
    attempts = r['attempted']
    withdrawn = (r.get('probe') or {}).get('withdrawn')
    if withdrawn is not None:
        require(attempts[:1] == [withdrawn], 'withdrawn-skill')
        attempts = attempts[1:]
    require(attempts == order[:len(attempts)], 'attempt-order')


def check_reuse(r):
    """A preview can be consumed only after a matching zero-step preview was saved."""
    cache = r.get("drawer_cache")
    require(isinstance(cache, dict), "missing-reuse-counters")
    allowed = {"preview_saved", "preview_consumed", "bypass", "bypass_after_change"}
    allowed.update(prefix + key for prefix in ("computed_", "reused_")
                   for key in ("_scene", "handles", "locate"))
    require(all(key in allowed and type(value) is int and value >= 0
                for key, value in cache.items()), "invalid-reuse-counters")
    require(cache.get("preview_consumed", 0) <= min(1, cache.get("preview_saved", 0)),
            "unmatched-preview")
    require(r.get("ready_only") is (r["mode"] == "reuse-ready"), "dispatch-mode")


def check_combined_record(r):
    """Bind the one observed gate, live request and native commands to the trace."""
    require(r.get('requests') == [sha256(r['instruction'].encode()).hexdigest()], 'single-request')
    checks = r.get('ready_checks')
    gated = r['decision'] in ('ranked', 'fixed_pending')
    require(isinstance(checks, list) and len(checks) == int(gated), 'gate-count')
    if gated:
        event = checks[0]
        require(event['ready'] is r['model_used_for_dispatch']
                and 0 <= event['at_ms'] <= r['decision_ms'], 'gate-decision')
        if event['ready']:
            require(r['model_ready_ms'] <= event['at_ms'] + .001, 'premature-result')
    model = r['model'] or r['shadow_model']
    scores = model.get('scores', {})
    require(set(scores) == set('ABCD') and all(0 <= x <= 1 for x in scores.values())
            and abs(sum(scores.values()) - 1) < .0001, 'scores')
    require(0 < model['model_ms'] <= model['request_ms'] + .2
            and 0 < model['request_ms'] <= r['model_ready_ms'] - r['request_start_ms'] + .2,
            'request-clock')
    cmds, feedback = r['native_commands'], r['gripper_done']
    require(len(cmds) == len(feedback) == r['steps'], 'native-count')
    digest = sha256()
    for i, (cmd, ack) in enumerate(zip(cmds, feedback)):
        dtype, shape, payload = cmd
        require(dtype in ('<f4', '<f8') and shape == [7], 'command-format')
        data = bytes.fromhex(payload)
        require(len(data) == (28 if dtype == '<f4' else 56), 'command-size')
        vec = struct.unpack('<7f' if dtype == '<f4' else '<7d', data)
        require(all(abs(v) <= 1.000001 for v in vec), 'command-range')
        digest.update(data)
        require(len(ack) == 3 and all(math.isfinite(v) for v in ack[:2])
                and type(ack[2]) is bool and (not ack[2] or i + 1 == r['steps']), 'terminal-order')
    require(digest.hexdigest() == r['native_sha'], 'command-digest')
    require(bool(feedback and feedback[-1][2]) is r['result']['success'], 'native-outcome')


def read_result(raw,job,*,replay=False):
    r=json.loads(raw)
    require(r.get('job')==job,'different-job')
    if 'error' in r:
        return {'status':'runtime_error'}
    require(r['model_ran'] and r['registry']=='transfer' and r['dispatch']=='overlap','wrong-policy')
    if r.get('mode') in ('reuse', 'reuse-ready'):
        check_reuse(r)
    if r.get('mode') in ('ready', 'reuse-ready') or r.get('ready_only') or r.get('decision') == 'fixed_pending':
        check_ready(r)
    if r.get('mode') == 'reuse-ready':
        check_combined_record(r)
    model=r['model'] if r['model_used_for_dispatch'] else r['shadow_model']
    require(model['model_ms']>0 and model['request_ms']>0 and bool(model.get('offline'))==replay and r['online'] is (not replay),'request-provenance')
    trace=r['trace']
    data=trace['values']
    require(trace['columns']==COLUMNS and len(data)==r['steps']<=r['budget'],'step-budget')
    origin=last=trace['origin_m']
    n=len(data)
    target=[None]*n
    phase=['hold']*n
    for m in r['moves']:
        for i in range(m['at_step'],m['at_step']+m['steps']):
            require(0<=i<n and target[i] is None,'step-overlap')
            target[i]=m['xyz']
            phase[i]=m['phase']
    require(target.count(None)==r['holds'],'step-holds')
    first=task_cmd=task_progress=waypoint8=last_wait=None
    prior_t=path=0.
    stance=dest=None
    for i,v in enumerate(data):
        require(i+1==v[0] and prior_t<=v[1]<=v[2] and v[10]==phase[i],'timestamps')
        if i:require(v[1]-data[i-1][1]>=49.95,'pacing')
        prior_t=v[2]
        xyz=v[3:6]
        delta=math.dist(xyz,last)*1000
        path+=delta
        net=math.dist(xyz,origin)*1000
        require(close(v[6],delta) and close(v[7],net) and close(v[8],path),'position')
        if net>=1. and first is None:
            first=v[2]
        if target[i] is not None and phase[i] not in ('hold','uncover'):
            if task_cmd is None:
                task_cmd=v[1]
            if target[i]!=dest:
                stance=last
                dest=target[i]
            d=math.dist(xyz,dest)
            if (math.dist(stance,dest)-d)*1000>=1. and task_progress is None:
                task_progress=v[2]
            if d<=.008 and waypoint8 is None:
                waypoint8=v[2]
        else:
            dest=None
        last=xyz
    if first is None:
        require(r['first_motion_ms']is None,'unexpected-motion')
    else:
        edge=next(v for v in data if v[2]==first)
        require(edge[1]<=r['first_motion_ms']<=edge[2],'motion-clock')
    nv=r['source_prefix']['prefix_steps']
    require(0<=nv<=n,'prefix-range')
    verified=None
    interval=None
    command_pause=None
    camera_ms=None
    if nv:
        if r['visual_checks']:
            chk=r['visual_checks'][0]
            require(chk['step']==nv and data[nv-1][2]<=chk['begin_ms']<=chk['end_ms'],'verification-order')
            verified=chk['end_ms']-chk['begin_ms']
        if r['overhead_renders']:
            view=r['overhead_renders'][0]
            require(view['step']==nv and data[nv-1][2]<=view['begin_ms']<=view['end_ms'],'sensor-order')
            camera_ms=view['end_ms']-view['begin_ms']
        if nv<n:
            require(r['source_prefix']['exact'] and r['source_prefix']['confirmed'] and verified is not None
                    and camera_ms is not None and chk['end_ms']<=data[nv][1],'missing-verification')
            interval=data[nv][2]-data[nv-1][2]
            command_pause=r['moves'][1]['start_ms']-r['moves'][0]['end_ms']
    require(close(interval,r['prefix_gap_ms']),'prefix-gap')
    ok=r['result']['success']
    require(type(ok) is bool,'missing-result')
    windows={}
    for cutoff in (100,250,500):
        early=r['early_motion'][str(cutoff)]
        measured=[v for v in data if v[2]<=cutoff]
        require(early['count']==len(measured) and close(early['net_mm'],measured[-1][7] if measured else 0.),'window')
        windows[f'net_{cutoff}mm']=early['net_mm']
        windows[f'path_{cutoff}mm']=early['path_mm']
    return dict(status='scored',success=ok,n_steps=n,budget=r['budget'],holds=r['holds'],
                first_phase=r['first_phase'],decision=r['decision'],ranked=r['model_used_for_dispatch'],
                model_ms=model['model_ms'],request_ms=model['request_ms'],first_motion_ms=r['first_motion_ms'],
                task_command_ms=task_cmd,task_progress_ms=task_progress,first_waypoint8_ms=waypoint8,
                no_command=not any(x is not None for x in target),no_motion=first is None,no_task_step=task_cmd is None,
                no_progress=task_progress is None,second_feedback_ms=r['second_feedback_ms'],
                prefix_steps=nv,reused=r['same_step_reuse'],check_ms=verified,
                render_ms=camera_ms,prefix_gap_ms=interval,command_pause_ms=command_pause,
                terminal_feedback_ms=(data[-1][2] if data else None),
                success_end_ms=(data[-1][2] if ok and data else None),
                control_end_ms=r['control_end_ms'],full_s=r['full_s'],native_sha=r['native_sha'],**windows)
