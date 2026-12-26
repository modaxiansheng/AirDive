import hashlib,random,subprocess,sys
from collections import Counter
from pathlib import Path
import pytest
import make_list as M
if not Path(M.SOURCE).is_file():
    pytest.skip("Set LIBERO_PLUS_TASKS to the upstream task_classification.json for regeneration tests",
                allow_module_level=True)
L=M.build();T,C,D=L['trial'],L['counted'],L['development'];key=lambda r:(r['suite'],r['variant_id'])
def test_groups():
    V=M.variants();n=[len(v) for v in V.values()];assert len(V)==40 and (min(n),max(n),sum(n))==(24,49,350+385+398+403) and all(len(set(v))==len(v) for v in V.values())
def test_counts():
    assert len(T)==720 and len(C)==10800 and len(D)==80;M.check(L);assert Counter(r['policy'] for r in C)=={p:2160 for p in M.POLICIES} and Counter(r['branch'] for r in T)=={b:240 for b in M.BRANCHES}
    s={key(r):r for r in T}.values();assert Counter((r['suite'],r['category']) for r in s)=={(a,c):12 for a in M.SUITES for c in M.CATS} and len({r['group'] for r in s})==40
def test_halves_and_overlap():
    one=[r for r in C if r['policy']=='SmolVLA' and r['branch']=='none']
    assert Counter((r['group'],r['half']) for r in one)=={(M.gname(g),h):n for g in M.GROUPS for h,n in (('calibration',8),('heldout',10))}
    a,b,d=({key(r) for r in one if r['half']==h} for h in ('calibration','heldout','x'));d={key(r) for r in D};assert (len(a),len(b),len(d))==(320,400,80) and not a&b and not a&d and not b&d
def test_seeds():
    for S in (T,C):
        z={}
        for r in S:z.setdefault((r['policy'],*key(r)),[]).append(r)
        assert all([r['branch'] for r in v]==list(M.BRANCHES) and len({(r['env_seed'],r['policy_seed']) for r in v})==1 for v in z.values())
    a={(r['variant_id'],r['suite'],r['policy'],r['branch']):r for r in T};assert all(r['policy_seed']!=a[r['variant_id'],r['suite'],r['policy'],r['branch']]['policy_seed'] and r['env_seed']==a[r['variant_id'],r['suite'],r['policy'],r['branch']]['env_seed'] for r in L['rerun'])
def test_prefix_balanced():
    x=[r['group'] for r in C if r['policy']=='X-VLA' and r['branch']=='none'];assert all(len(set(x[i:i+40]))==40 for i in range(0,720,40))
def test_instruction():
    assert all(r['variant'].startswith(r['instruction'].replace(' ','_')) for r in T+C) and {r['instruction'] for r in C}=={t.replace('_',' ') for v in M.TASKS.values() for t in v}
def test_deterministic(tmp_path):
    random.seed(5);h=[]
    for i in 'ab':subprocess.run([sys.executable,'-B',M.__file__,str(tmp_path/i),M.SOURCE],check=True,env={'PYTHONHASHSEED':str(ord(i))},capture_output=True);h.append([hashlib.sha256((tmp_path/i/f'{n}.csv').read_bytes()).hexdigest() for n in L])
    here=Path(M.__file__).parent/'lists';assert h[0]==h[1]==[hashlib.sha256((here/f'{n}.csv').read_bytes()).hexdigest() for n in L]
