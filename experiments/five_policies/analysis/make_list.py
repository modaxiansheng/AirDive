"""python3 make_list.py OUTDIR [task_classification.json] : development.csv (80 starts), trial.csv (720 episodes), counted.csv (10,800), rerun.csv (600, optional blocks of 200).
Everything follows from the official LIBERO-Plus table and one generator, random.Random(20261228). No result is read.
Order of the draws: for each of the 40 groups in the order of GROUPS 20 variants without replacement from the group sorted by official id (2 development, 8 calibration, 10 held out), then the 8 groups whose second development start joins the trial (2 per suite and category)."""
import csv,hashlib,json,os,random,re,sys,zlib
from collections import Counter
from pathlib import Path
SEED=20261228
SOURCE=os.environ.get("LIBERO_PLUS_TASKS", str(Path(__file__).with_name("task_classification.json")))
SOURCE_SHA='faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6'
SUITES=('libero_spatial','libero_object');CATS={'robot':'Robot Initial States','layout':'Objects Layout'};BRANCHES=('none','look','restart')
POLICIES={'Pi0.5':'P','OpenVLA-OFT-R':'R','OpenVLA-OFT-S':'S','X-VLA':'X','SmolVLA':'M'}
LIMIT={'libero_spatial':330,'libero_object':420};USUAL={'libero_spatial':220,'libero_object':280};RESTART={'libero_spatial':150,'libero_object':190}
NDEV,NCAL,NHELD,NRERUN=2,8,10,40
B='pick_up_the_black_bowl_%s_and_place_it_on_the_plate';O='pick_up_the_%s_and_place_it_in_the_basket'
TASKS={'libero_spatial':[B%x for x in ('between_the_plate_and_the_ramekin','next_to_the_ramekin','from_table_center','on_the_cookie_box','in_the_top_drawer_of_the_wooden_cabinet','on_the_ramekin','next_to_the_cookie_box','on_the_stove','next_to_the_plate','on_the_wooden_cabinet')],
 'libero_object':[O%x for x in ('alphabet_soup','cream_cheese','salad_dressing','bbq_sauce','ketchup','tomato_sauce','butter','milk','chocolate_pudding','orange_juice')]}
GROUPS=[(s,t,c) for s in SUITES for t in range(10) for c in CATS];gname=lambda g:f'{g[0]}/{g[1]}/{g[2]}'
def variants(source=SOURCE):
    """group -> [(official id, variant name)], sorted by id."""
    raw=Path(source).read_bytes();assert hashlib.sha256(raw).hexdigest()==SOURCE_SHA,'another task_classification.json';D=json.loads(raw);V={g:[] for g in GROUPS}
    for s in SUITES:
        for c,cat in CATS.items():
            for e in D[s]:
                if e['category']!=cat:continue
                m=re.fullmatch(r'(.*)_view_0_0_100_0_0_initstate_(\d+)' if c=='robot' else r'(.*?)(?:_add_(\d+)|_level\d+_sample\d+)',e['name']);t=TASKS[s].index(m[1])
                if c=='robot':assert (int(m[2])-1)%10==t,e        # LIBERO-Plus numbers its robot starts so; confirms the task number
                V[s,t,c].append((e['id'],e['name']))
    return {g:sorted(v) for g,v in V.items()}
def draw(source=SOURCE):
    rng=random.Random(SEED);V=variants(source);n=NDEV+NCAL+NHELD;pick={g:rng.sample(V[g],n) for g in GROUPS}
    dev={g:v[:NDEV] for g,v in pick.items()};cal={g:v[NDEV:NDEV+NCAL] for g,v in pick.items()};held={g:v[NDEV+NCAL:] for g,v in pick.items()}
    extra=[g for s in SUITES for c in CATS for g in sorted(rng.sample([g for g in GROUPS if (g[0],g[2])==(s,c)],2))];return dev,cal,held,extra
def start(g,v,half):
    s,t,c=g;return dict(suite=s,task=t,group=gname(g),category=c,variant=v[1],variant_id=v[0],half=half,instruction=TASKS[s][t].replace('_',' '),limit=LIMIT[s],usual_limit=USUAL[s],restart_at=RESTART[s],env_seed=v[0])
def episode(p,x,b,phase,rep=0):
    """Seeds depend on the start (and the repeat) only, so the three branches and the five policies of a start share them."""
    k=f"{x['suite'][7]}{x['task']}{x['category'][0]}-v{x['variant_id']}";return dict(eid=f"{POLICIES[p]}-{k}-{b}-r{rep}",phase=phase,policy=p,branch=b,rep=rep,policy_seed=zlib.crc32(f'plus|{k}|r{rep}'.encode()),**x)
def build(source=SOURCE):
    dev,cal,held,extra=draw(source);first=[(g,dev[g][0]) for g in GROUPS];second=[(g,dev[g][1]) for g in extra];used={v for _,v in first+second}
    trial=[start(g,v,'development') for g,v in first+second];count=[start(g,D[g][i],h) for h,D,n in (('calibration',cal,NCAL),('heldout',held,NHELD)) for i in range(n) for g in GROUPS]
    return dict(development=[dict(start(g,v,'development'),in_trial=int(v in used and (g,v) in first+second)) for g in GROUPS for v in dev[g]],
        trial=[episode(p,x,b,'trial') for p in POLICIES for x in trial for b in BRANCHES],counted=[episode(p,x,b,'counted') for p in POLICIES for x in count for b in BRANCHES],
        rerun=[episode(p,x,b,'rerun',1) for b in BRANCHES for p in POLICIES for x in trial[:NRERUN]])
def check(L):
    T,C=L['trial'],L['counted'];key=lambda r:(r['suite'],r['variant_id'])
    assert (len(L['development']),len(T),len(C),len(L['rerun']))==(80,720,10800,600);E=[r['eid'] for r in T+C+L['rerun']];assert len(E)==len(set(E))
    assert len({r['group'] for r in C})==40 and not {key(r) for r in L['development']}&{key(r) for r in C};assert {key(r) for r in T}=={key(r) for r in L['development'] if r['in_trial']} and len({key(r) for r in T})==48
    for p in POLICIES:
        for g in map(gname,GROUPS):
            x=[r for r in C if r['policy']==p and r['group']==g];assert Counter((r['half'],r['branch']) for r in x)=={(h,b):n for h,n in (('calibration',8),('heldout',10)) for b in BRANCHES} and len({key(r) for r in x})==18
    for S in (T,C,L['rerun']):
        z={}
        for r in S:z.setdefault((*key(r),r['rep']),set()).add((r['env_seed'],r['policy_seed'],r['limit'],r['instruction'],r['half']))
        assert all(len(v)==1 for v in z.values())
def text(R):
    import io;f=io.StringIO();w=csv.DictWriter(f,list(R[0]),lineterminator='\n');w.writeheader();w.writerows(R);return f.getvalue()
def read(path):
    with open(path,newline='',encoding='utf8') as f:return list(csv.DictReader(f))
if __name__=='__main__':
    L=build(*sys.argv[2:3]);check(L);out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    for n,R in L.items():(out/f'{n}.csv').write_text(text(R),encoding='utf8');print(n,len(R),hashlib.sha256(text(R).encode()).hexdigest())
