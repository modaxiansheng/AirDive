"""Offline check of AirDive Table 72. Python 3.9+, no simulator or network."""
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
import csv
import hashlib
import json
from pathlib import Path
import sys

if not __debug__:
    raise SystemExit("Run without -O to check all assertions.")
if len(sys.argv) > 2:
    raise SystemExit("Usage: python3 -IBS verify.py [AirDive directory]")
root = Path(sys.argv[1]) if len(sys.argv)==2 else Path(__file__).resolve().parent / "source"
pin = '93a88a60a223427cefc5856d16dcbde6f47718af'
expected = {
    "controllers/libero_plus/data/episodes.csv": "62547385b1f0ecd2ad859ba4da5d1591eaa43b9abb823bd8a4f5c19d115b70e4",
    "controllers/libero_plus/data/outcomes.csv": "2328f26982923df5e1cdaaad83908dfd87d3bbf0192006a63ff90b4ecef594e5",
    "controllers/robocasa365/outcomes.csv": "25d106a4f64dee0f054188efdbbd7bd209cf44b30e297f81dcf92540476d551c",
    "controllers/robodojo/outcomes.csv": "3bd4039e03ff0801ded38dd1a4948de63fb1fd81ba653b1845e34e9d5369cfd5",
    "controllers/robotwin/results/episodes.csv": "9089540700cf24e32b77a4a83a322601d0e95e3673e836691a6a311dad023198",
    "experiments/coverage/libero90.csv": "9eba5088c043ee526eaf516e3ba1bd902aff36aa2c342ba63d8602bf6292b41d",
    "results/base-paired.csv": "40766ec6e83729098348d32a5899250b6bad51ac317cc632cd8686b10878ff51",
    "results/checkpoint/pro-joint.csv": "3b52b80eb3dfaa2386174b7445faa7d0e0e5b966262a1097fbcfc742d86be349",
    "results/reproduction/scores.csv": "9f64a0ab7fde877dcf7953fb56de3a9fe3da1ff15359785d8649d733cbad9bb2",
    "results/reproduction/splits.csv": "eaedd0420e6edcb465dd0e89d5b77e960ad09cdff5a23e66d40d05f3416baf90",
    "results/reproduction/starts.csv": "72c313b321b1e4d26b0464a36e4ea443207c2df15f6c76875db21a050f1b116b"
}
for name, digest in expected.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name

def rows(name):
    with (root / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def unique(records, key):
    index = {key(r): r for r in records}
    assert len(index) == len(records)
    return index

def pct(value, decimals=2):
    return str((100*Decimal(value.numerator)/value.denominator).quantize(
        Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))

def summarize(values):
    wins = sum(values)
    return {'wins': wins, 'starts': len(values), 'pooled_pct': pct(Fraction(wins, len(values)))}

ledger = unique(rows('results/reproduction/starts.csv'), lambda r:r['start_id'])
assert len(ledger) == 31330
groups = defaultdict(list)
split = defaultdict(list)
for r in ledger.values():
    assert r['success'] in ('0','1')
    groups[r['setting']].append(int(r['success']))
    split[r['setting'],r['split']].append(int(r['success']))
sc = unique(rows('results/reproduction/scores.csv'), lambda r:r['setting'])
sp = unique(rows('results/reproduction/splits.csv'), lambda r:(r['setting'],r['split']))
assert sc.keys() == groups.keys() and sp.keys() == split.keys()
report = {}
for k, values in groups.items():
    out = summarize(values)
    assert (out['wins'],out['starts'],out['pooled_pct']) == (int(sc[k]['wins']),int(sc[k]['starts']),sc[k]['pooled_pct'])
    parts = {label:summarize(a) for (group,label),a in split.items() if group == k}
    for label, p in parts.items():
        z = sp[k,label]
        assert (p['wins'], p['starts'], p['pooled_pct']) == (int(z['wins']),int(z['starts']),z['pooled_pct'])
    score = out['pooled_pct']
    if k == 'dojo':
        assert len(parts) == 5
        score = pct(sum(Fraction(part['wins'],part['starts']) for part in parts.values()) / 5)
    assert score == sc[k]['score_pct']
    out.update(reported_pct=score, splits=parts)
    report[k] = out

# Independently match every Base, LIBERO-90 and Plus run to the raw per-start files.
base = unique(rows('results/base-paired.csv'),lambda r:(r['suite'],int(r['task']),int(r['episode'])))
assert set(base) == {(s,t,e) for s in ('libero_10','libero_goal','libero_object','libero_spatial') for t in range(10) for e in range(50)}
for (s,t,e),r in base.items():
    a = ledger[f'base/{s}/{t}/{e}']
    assert r['seed'] == '2026' and (a['split'],a['success']) == (s,r['joint_success'])
assert sum(int(r['joint_ranked']) for r in base.values()) == 53
ninety = unique(rows('experiments/coverage/libero90.csv'),lambda r:(int(r['task']),int(r['start'])))
assert set(ninety) == {(t,e) for t in range(90) for e in range(50)}
for (t,e),r in ninety.items():
    assert ledger[f'ninety/{t}/{e}']['success'] == r['success']
episodes = unique(rows('controllers/libero_plus/data/episodes.csv'),lambda r:r['uid'])
outcomes = unique(rows('controllers/libero_plus/data/outcomes.csv'),lambda r:r['uid'])
assert len(episodes)==10030 and episodes.keys()==outcomes.keys()
task_rates = defaultdict(list)
for uid,r in episodes.items():
    s,t = r['suite'],int(r['task'])
    job = dict(episode=int(r['episode']),seed=int(r['seed']),suite=s,task=t,variant='plus')
    assert job['seed'] == 7 and job['episode'] == 0
    assert hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()[:16]==uid
    a,b = ledger[f'plus/{s}/{t}'],outcomes[uid]
    assert (a['ledger_id'],a['task'],a['success'],a['split']) == (uid,r['base_task'],b['success'],r['perturbation'])
    assert b['attempt']=='1' and 0 <= int(b['steps']) <= int(r['step_limit'])
    task_rates[s,r['base_task']].append(int(b['success']))
assert len(task_rates) == 40
assert sum(int(r['model_asked']) for r in outcomes.values()) == 265
macro = sum(Fraction(sum(v),len(v)) for v in task_rates.values()) / 40
assert pct(macro) == report['plus']['reported_pct']
report['plus']['equal_task_pct_8dp'] = pct(macro,8)
report['plus']['pooled_pct_8dp'] = pct(Fraction(sum(groups['plus']),len(groups['plus'])),8)

# Check source membership and every recorded outcome by a deterministic key.
# LIBERO-90's compact export records binary outcomes only.
from collections import Counter
import math

seen = set()
def visit(key, r, status='scored', result='success', motion=None, digits=None):
    assert key not in seen, key
    seen.add(key)
    y = ledger[key]
    assert y['status'] == status, key
    if status == 'unresolved':
        assert r[result] == '' and y['success'] == '0', key
    else:
        assert r[result] in ('0','1') and r[result] == y['success'], key
    if 'uid' in r: assert y['ledger_id'] == r['uid'], key
    if motion is not None:
        assert bool(r[motion]) == bool(y['motion_ms']), key
        if r[motion]:
            t = float(y['motion_ms'])
            actual = float(r[motion])
            assert math.isfinite(actual) and actual>=0
            if digits is None: assert abs(t-actual)<0.0005, key
            else: assert round(t,digits)==actual, key
    return y

for (s,t,e),r in base.items():
    visit(f'base/{s}/{t}/{e}',r,result='joint_success',motion='joint_motion_ms')
for (t,e),r in ninety.items():
    visit(f'ninety/{t}/{e}',r)
for uid,r in episodes.items():
    visit('plus/{suite}/{task}'.format(**r),outcomes[uid],motion='first_motion_ms',digits=1)

pro = rows('results/checkpoint/pro-joint.csv')
pro_cells=defaultdict(list)
axes={'lan':'Language','task':'Task','object':'Object','swap':'Swap'}
for r in pro:
    y=visit('pro/{family}/{axis}/{task}/{episode}'.format(**r),r,motion='motion_ms')
    assert r['seed']=='2026' and axes[r['axis']]==y['split']
    pro_cells[r['family'],r['axis']].append(r)
assert len(pro_cells)==16
assert {s for s,a in pro_cells}=={s for s,t,e in base}
for cell,items in pro_cells.items():
    assert {(int(r['task']),int(r['episode'])) for r in items}=={(t,e) for t in range(10) for e in range(50)}
task_swap=summarize([int(r['success']) for r in pro if r['axis'] in ('task','swap')])
assert (task_swap['wins'],task_swap['starts'])==(3172,4000)

twin = rows('controllers/robotwin/results/episodes.csv')
assert len(set((r['task'],r['seed']) for r in twin))==250
assert all(v==5 for v in Counter(x['task'] for x in twin).values())
for r in twin:
    y=visit('twin/'+r['slot'],r,r['status'],motion='first_motion_ms',digits=1)
    assert y['task']==r['task'] and y['split']=='Randomized'
for r in rows('controllers/robocasa365/outcomes.csv'):
    status='declined' if r['part']=='(refused)' else 'scored'
    y=visit('casa/'+r['index'],r,status,motion='first_motion_ms',digits=0)
    assert y['setting']==r['kind'] and y['task']==r['task']
for r in rows('controllers/robodojo/outcomes.csv'):
    y=visit('dojo/{task}/{seed}/{layout}'.format(**r),r,r['status'],motion='first_motion_ms',digits=1)
    assert y['task']==r['task'] and y['split']==r['capability'] and y['scored_layout']==r['scored_layout']
assert seen==set(ledger)
times=defaultdict(list)
for r in ledger.values():
    val=float(r['motion_ms']) if r['motion_ms'] else math.inf
    assert (not r['motion_ms'] or math.isfinite(val)) and val>=0
    assert int(val<5000)==int(r['motion_lt_5s'])
    for group in [(r['setting'],'all'),(r['setting'],r['split'])]:
        times[group].append((val,int(r['success']),r['status']))
def time_at(v):
    v=sorted(v)
    if not v: return 'Inf'
    t=v[(95*len(v)+99)//100-1]
    return 'Inf' if math.isinf(t) else f'{t/1000:.3f}'
for (k,s),items in times.items():
    line=sc[k] if s=='all' else sp[k,s]
    vals=[v for v,_,_ in items]
    subset=[v for v in vals if math.isfinite(v)]
    assert (len(subset),len(vals)-len(subset))==(int(line['measured']),int(line['no_motion']))
    assert sum(v<5000 for v in vals)==int(line['moved_lt_5s'])
    assert sum(w for v,w,_ in items if v<5000)==int(line['wins_lt_5s'])
    assert (time_at(subset),time_at(vals))==(line['p95_s'],line['full_p95_s']), (k,s,time_at(subset),time_at(vals))
    if s=='all':
        report[k].update(status_counts=dict(Counter(x[2] for x in items)),
            p95_observed_seconds=time_at(subset),p95_including_missing_seconds=time_at(vals))
print(json.dumps(dict(commit=pin,source='https://github.com/modaxiansheng/AirDive/tree/'+pin,
    input_csvs=len(expected),starts=len(ledger),raw_records_matched=len(seen),
    additional_summary_pro_task_swap=task_swap,settings=report),ensure_ascii=False,indent=2,sort_keys=True))
