"""Standalone, read-only consistency checks on native number-controller logs."""
import json
from pathlib import Path
import math


def require(cond, label):
    if not cond:
        raise ValueError(label)


def finite(v):
    return type(v) in (int,float) and math.isfinite(v)


def audit(path):
    directory=Path(path)
    result=json.loads((directory/'number.json').read_bytes())
    events=[json.loads(line) for line in (directory/'number-events.jsonl').read_text().splitlines()]
    native=result['native']
    require(type(native['success']) is bool and result['success'] is native['success'],'native success')
    require(finite(native['score']) and 0 <= native['score'] <= 100 and
            (not native['success'] or native['score']==100),'native score')
    require(native['protocol']=='robodojo_rgbd' and result['model_calls']==0,'observation protocol')
    n=result['steps']
    require(type(n) is int and 0<=n<=result['max_steps'],'budget')
    frames=[r for r in events if r['event']=='feedback']
    require([f['step'] for f in frames]==list(range(n+1)),'step sequence')
    motion=None
    for j,frame in enumerate(frames):
        measured=frame['observed_ms']
        require(finite(measured) and 0<=measured<=result['elapsed_s']*1000,'measurement time')
        require(frame['dispatch_ms'] is None if j==0 else finite(frame['dispatch_ms'])
                and frames[j-1]['observed_ms']<=frame['dispatch_ms']<=measured,'dispatch time')
        for arm in ('left','right'):
            pos=frame['xyz'][arm]
            gap=frame['opening'][arm]
            require(len(pos)==3 and all(map(finite,pos)) and finite(gap) and 0<=gap<=1,'proprioception')
        dist=max(math.dist(frame['xyz'][k],frames[0]['xyz'][k]) for k in ('left','right'))
        require(math.isclose(dist,frame['displacement_m'],abs_tol=1e-7),'displacement')
        if motion is None and j and frame['displacement_m'] >= .001:
            motion=measured
    require(motion==result['first_motion_ms'],'motion time')
    require((frames[1]['dispatch_ms'] if n else None)==result['first_joint_dispatch_ms'],'first dispatch')
    segments=[r for r in events if r['event']=='segment']
    require(len(segments)==result['calls'],'segment count')
    cursor=0
    for row in segments:
        require(row['at_step']==cursor and type(row['steps']) is int and row['steps']>=0,'segment timeline')
        cursor+=row['steps']
    require(cursor+native['home_steps']==n,'home steps')
    require(result['strokes']==sum(r['event']=='stroke' for r in events),'stroke count')
    require([r for r in events if r['event']=='read']==([result['readings']] if result['readings'] else []),'digit log')
    return result


if __name__=='__main__':
    import sys
    for item in sys.argv[1:]:
        print(json.dumps(audit(item),allow_nan=False))
