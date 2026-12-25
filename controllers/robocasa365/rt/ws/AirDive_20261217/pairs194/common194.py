"""No model, simulator or socket access."""
from pathlib import Path
import hashlib,json,os
D=Path(__file__).resolve().parent
HOST_ROOT=Path(os.environ['CASA540_PROJECT'])
MODEL='Qwen2.5-VL-3B-Instruct'
WEIGHTS=HOST_ROOT.parent/'robotwin_20261216/checkpoints'/MODEL
A='f797d8d162a2667dd45106e0c120b65f04efc93c85d53f10217e42ee410e2767'
GENERIC='87ddb00e550b15b2348536219e05f070fbe2297a406b7d3933aafbb041731c4e'
B='5853f0373b41b586d9e947380601df59060eb7c3cfef4a8672f9f2c5829947eb'
INFO=dict(ready=True,device='cpu',model=MODEL,dtype='float32',threads=4)
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def read(f):
    need(f.resolve()==f and f.is_file(),str(f))
    x=json.loads(f.read_bytes());json.dumps(x,allow_nan=False);return x
def sha(f):
    need(f.resolve()==f and f.is_file(),str(f));return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x,replace=False):
    path=f.with_suffix('.tmp')
    with path.open('x')as w:w.write(json.dumps(x,sort_keys=True,allow_nan=False)+'\n')
    need(replace or not f.exists(),'would overwrite');path.replace(f)
def roster():
    need(sha(D/'plan.jsonl')==PLAN and sha(D/'prior-images.json')==IMAGES,'prior or manifest changed')
    rows=list(map(json.loads,(D/'plan.jsonl').read_bytes().splitlines()))
    need(rows==expected(),'invalid fixed schedule')
    return rows
def expected():
    rows=[]
    for j in range(4):
        job=dict(task='OpenDrawer',split='target',seed=50+j)
        uid=hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()[:16]
        for arm in ('AB' if j%2==0 else 'BA'):
            rows.append(dict(job=job,uid=uid,slot=len(rows)+1,arm=arm,budget=750,max_plans=1,development=True,layout_verified=False))
    return rows
def visual(fields):
    return hashlib.sha256(json.dumps([fields[k]for k in ('rgb','depth','K','T')],separators=(',',':')).encode()).hexdigest()
def collision(row,seen,archive):
    """Exempt the opposite arm of this exact job. Other overlaps must remain visible."""
    return any(row[k]in archive[k]or any(r[k]==row[k]and
        not (r['uid']==row['uid']and r['job']==row['job']and r['arm']!=row['arm'])for r in seen)
        for k in ('visual','rgb'))
def seal():
    files=set()
    for row in (D/'frozen.sha256').read_text().splitlines():
        h,name=row.split('  ');f=D/name
        need(D in f.parents and f not in files and sha(f)==h,name);files.add(f)
    need({f for f in D.rglob('*.py') if f.relative_to(D).parts[0]not in ('home','tmp','cache')}=={p for p in files if p.suffix=='.py'},'python inventory')
    return sha(D/'frozen.sha256')

OLD135='5e02f6790b8e5294a865ccf56b27f262aac362c8ecf6408d54b8b00a648f16ba'
OLD151='824d1a6b2df75fd5e32a34f4fe6dad60606b5458ed97e33e861b4f9c50c6eb5e'

OLD156='308a0eb220edeabee198111ea900743e733a013551cbe892f8c437e62ba19872'
FINAL151='8d72e9ae66fe7cf7efd7aa8beb524b5331f81453e7d179072e45d27991515552'
FINAL156='44ab196b9a1d49f15b576292237ba5189234225d712cd2ec99ceb0c9884576ce'
STATE156='c737d7582da0b6d192faf81220784184d25d845d3b219d3cf4de8359fe03d3cc'
def previous156(root,live=True):
    need(sha(root/'frozen.sha256')==OLD156 and sha(root/'summary.json')==FINAL156 and sha(root/'state.json')==STATE156,'156 identity')
    state=read(root/'state.json');summary=read(root/'summary.json')
    need((root/'guard.pid').read_bytes()==b'830638\n'and state['pid']==830638 and state['event']=='finished'and state['summary_sha']==FINAL156 and state['prior151']==FINAL151,'156 predecessor')
    gate=dict(reason='no trim',**{'continue':False})
    need(summary['scored']==state['scored']==len(summary['rows'])==2 and summary['phase_gate']==state['phase_gate']==gate and summary['matched']==1,'156 registered early stop')
    for sub in ('runs','observations'):
        need({f.name for f in (root/sub).iterdir()}=={'01','02'},'156 extra slot')
    need(not any((root/'logs'/k).exists()for k in ('03.log','04.log')),'156 unexpected tail')
    if live:need(not Path('/proc/830638').exists(),'156 guard remains')
    for i,x in enumerate(summary['rows']):
        r=root/'runs'/('%02d'%(i+1));ex=read(r/'exit.json')
        need(x==read(r/'receipt.json')and x['slot']==i+1 and x['arm']=='AB'[i]and ex['code']==0,'156 receipt')
        if live:need(not Path('/proc/'+str(ex['pid'])).exists(),'156 worker remains')
    return FINAL156

OLD166='415d8b3be44f673d9b3634cf5265b121817464d8ffdc4356356159f03202f7d8'
STATE166='26f7b4f43e7d2e7b19ebd7e2c2c79eabbf5577e9130db82a3f3a5efac680f7dc'
FINAL166='2f35fb0427a303b842b1db55d71c8da756e798e7610de88cfa4343e9999eec00'
OLD173='d6efc25574ebdb89e4c65750e42416d1049271bcde502631f6447a4cce7a6ef9'
FINAL173='1e89359970f0a03d8981c8dc5802d40497ba13bdb9cfd6ef583d0de8ad213889'
PLAN='f8c28475970f464939157f2b649cf95cc1d190c84b91b938a4fa50a681a42caa'
IMAGES='87542fe4b1214b7ce8194caf1db289f7dd5189d00bf9bc8dc07dafa0056f1f62'
OLD174='1a5b002083d8330bcff0e310373980313640a7e3ab4e6311fd5b63e815c5efce'
FINAL174='d1a882855e5913327709531b3157ced0883dac5a0b6967028ca1a9e8d72535af'
STATE174='1be0b79d7c2eb1eba1c0a3aa3b813ae579223bc17aac95db4a633567b5e3f250'
OLD177='82424086048266d6d06d52610e0542dee4ac23357beb2b445f94216190570222'
OLD185='496c3ce5771562241f04b592d042e0039d3587f2d9f37ee6bc125da98700fdeb'
STATE185='37749e22fb0077d95437522fa1eb70e1bc4a251e66c36c9a56ae02568a3ee0d9'
FINAL185='3770f8d64630de86b3679c966f8805b572c951a45c93d50039c398f7739a5f64'
OLD193='3184d061913b0a456ddba534b51747842333099bd93c327fbc019cd50443fe23'
FINAL193='7b43bed387427349c7aaceddf9f92a3e288b5947e157d9903f59c8346d966166'
STATE193='0f915a81b5a2a12dffcd22fd58f6e725dc14cbaa8e6095e894530cab749c4ecc'
