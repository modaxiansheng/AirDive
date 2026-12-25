"""The evaluator uses task and condition identifiers solely for scheduling and accounting."""
from hashlib import sha256
from pathlib import Path
from collections import Counter
import json,os,sys

def digest(p):return sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def uid(job):return sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()[:16]
def manifest():
    files=['plan.py','bench.py','paced.sh','strategy.py','footprint.py','insert.py','exposure.py','v4.py','lateral.py','pots.py','offline.py','rewrite.py','server.json']
    files+=sorted(str(p) for p in Path('src').rglob('*.py'))
    prev=set()
    cfg={}
    for label,root in [('dev',Path('.')),('new',Path('holdout'))]:
        files.extend(str(root/p) for p in ('draw.json','jobs.jsonl','inputs.json'))
        draw=read(root/'draw.json')
        old=set(map(tuple,draw['excluded']))
        assert len(old)==(168 if label=='dev' else 448)
        if label=='new':assert prev==old
        assert draw['jobs_sha']==digest(root/'jobs.jsonl')
        rows=[json.loads(t) for t in (root/'jobs.jsonl').read_text().splitlines()]
        keys=[uid(j) for j in rows]
        assert len(keys)==len(set(keys))==280 and set(keys)==set(read(root/'inputs.json'))
        assert keys==[r['uid'] for r in draw['records']]
        assert all(j['suite']==r['suite'] and j['task']==r['task'] and j['seed']==j['episode']==0 and
           j['variant']=='plus' for r,j in zip(draw['records'],rows))
        assert all((j['suite'],j['task']) not in old for j in rows)
        prev=old|{(j['suite'],j['task'])for j in rows}
        cells=[(r['suite'],r['base'],r['perturbation'])for r in draw['records']]
        assert len(set(cells))==280 and set(Counter(k[2] for k in cells).values())=={40}
        assert set(Counter(k[:2] for k in cells).values())=={7}
        cfg[label]=rows
    return dict(files={p:digest(p)for p in files},schedule=cfg,order=['dev','new'],step_hz=20,
                sensor='wrapped RGB-D at 256x256',settle=10,language='one request on zero-step rejection',
                model=read('server.json'),mesa_threads=2,model_threads=3)
def steps(cfg):
    for label in cfg['order']:
        for i,j in enumerate(cfg['schedule'][label]):
            yield label,i,j,Path(label)/(uid(j)+'.json')
if __name__=='__main__':
    with open('manifest.json','x') as f:json.dump(manifest(),f,sort_keys=True,indent=2)
    Path('manifest.sha256').write_text(digest('manifest.json')+'  manifest.json\n')
