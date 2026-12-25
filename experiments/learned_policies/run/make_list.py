"""python make_list.py OUT.csv [CAMERA_ROSTER.json] : the 7,440 episodes of RULES.md sections 1 and 2. Everything follows from the seed and the numbers; no result is read.
One generator, random.Random(20261226), used in this order: 30 starts per task (first 12 calibration, last 18 held out), then the noise starts, then the split starts."""
import csv,json,random,sys,zlib
from collections import Counter
SEED=20261226;DEV=(0,1,2,8,44)
PRO=[('libero_spatial_swap',t) for t in range(10)]+[('libero_spatial_task',t) for t in range(10)]+[('libero_object_swap',t) for t in (0,1,7)]+[('libero_object_task',t) for t in (0,1,2,7)]
VLA=('OpenVLA-OFT','Pi0.5');CONTROL='GeometryFB';POL=('Geometry',)+VLA;LIMIT={'libero_spatial':220,'libero_object':280}
SHORT={'Geometry':'G',CONTROL:'F','OpenVLA-OFT':'O','Pi0.5':'P'};PARTS=dict(main=4860,control=1620,split=240,noise=720)
def row(p,suite,t,s,branch,rep,purpose,half):
    # Policy seed: rule of the trial (crc32 of the episode name). All branches of one start share it, a rerun gets another one.
    return dict(eid=f"{SHORT[p]}-{suite}-t{t}-s{s}-{branch}-r{rep}",purpose=purpose,half=half,policy=p,variant='pro',suite=suite,task=t,start=s,env_seed=s,branch=branch,rep=rep,
                policy_seed=0 if p.startswith('Geometry') else zlib.crc32(f'full|{suite}|t{t}|s{s}|a|r{rep}'.encode()),limit=LIMIT[suite.rsplit('_',1)[0]])
def spread(rng,held,total):
    """total held-out starts, tasks as equal as possible; which tasks get one more is drawn."""
    base,more=divmod(total,len(PRO));extra=set(rng.sample(PRO,more));return {k:sorted(rng.sample(held[k],base+(k in extra))) for k in PRO}
def draw():
    rng=random.Random(SEED);free=[s for s in range(50) if s not in DEV]
    pick={k:rng.sample(free,30) for k in PRO};cal={k:v[:12] for k,v in pick.items()};held={k:v[12:] for k,v in pick.items()}
    return cal,held,spread(rng,held,60),spread(rng,held,120)
def build():
    cal,held,noise,split=draw();R=[]
    # Order inside a policy: main first, start by start over all tasks (so every prefix is balanced over the tasks), then split, then noise.
    def block(p,purpose,sets,half,branches,reps):
        for i in range(max(map(len,sets.values()))):
            for k in PRO:
                if i<len(sets[k]):
                    for rep in reps:
                        for b in branches:R.append(row(p,*k,sets[k][i],b,rep,purpose,half))
    for p in POL+(CONTROL,):
        what='control' if p==CONTROL else 'main'
        block(p,what,cal,'calibration',('initial','look'),(0,));block(p,what,held,'heldout',('initial','look'),(0,))
        if p in VLA:block(p,'split',split,'heldout',('split',),(0,))
        if p!=CONTROL:block(p,'noise',noise,'heldout',('initial','look'),(1,2))
    return R
def check(R):
    assert len(R)==7440==len({r['eid'] for r in R}) and Counter(r['purpose'] for r in R)==PARTS and not {r['start'] for r in R}&set(DEV)
    cal,held,noise,split=draw();assert sum(map(len,noise.values()))==60 and sum(map(len,split.values()))==120
    for k in PRO:
        assert len(set(cal[k]))==12 and len(set(held[k]))==18 and not set(cal[k])&set(held[k]) and set(noise[k])<=set(held[k]) and set(split[k])<=set(held[k])
        assert len(noise[k]) in (2,3) and len(split[k]) in (4,5)
        for p in POL+(CONTROL,):
            x=[r for r in R if r['policy']==p and (r['suite'],r['task'])==k and r['purpose'] in ('main','control')];assert Counter((r['half'],r['branch']) for r in x)=={(h,b):n for h,n in (('calibration',12),('heldout',18)) for b in ('initial','look')}
def same(R,path):
    """Rebuild check: the file is exactly what this program makes."""
    with open(path,newline='',encoding='utf8') as f:return [{k:str(v) for k,v in r.items()} for r in R]==[dict(r) for r in csv.DictReader(f)]
def overlap(roster):
    cam={(c['suite'],c['task'],c['episode']) for c in json.load(open(roster))};cal,held,noise,split=draw();out=dict(camera_starts=len(cam),camera_starts_in_our_tasks=sum(k[:2] in PRO for k in cam))
    for n,d in (('calibration',cal),('heldout',held),('noise',noise),('split',split)):out[n]=dict(ours=sum(map(len,d.values())),shared=sum((*k,s) in cam for k,v in d.items() for s in v))
    out['per task (calibration, heldout)']={f'{k[0]}/{k[1]}':[sum((*k,s) in cam for s in cal[k]),sum((*k,s) in cam for s in held[k])] for k in PRO}
    out['shared starts']=[[*k,s] for k in PRO for s in sorted(cal[k]+held[k]) if (*k,s) in cam];return out
if __name__=='__main__':
    R=build();check(R);assert R==build()
    if len(sys.argv)>2:open(sys.argv[2+1],'w').write(json.dumps(overlap(sys.argv[2]),indent=1)+'\n')
    with open(sys.argv[1],'w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,list(R[0]),lineterminator='\n');w.writeheader();w.writerows(R)
    assert same(R,sys.argv[1]);print('ok',len(R),dict(Counter(r['purpose'] for r in R)),dict(Counter(r['policy'] for r in R)))
