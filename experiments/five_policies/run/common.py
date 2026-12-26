"""Places, hashes, claims and rows. Shared by episode.py, launch.py, compare.py (standard library only).
S = this study's folder (code and lists). H = the folder FIVE_HOME (weights, environments, results). A phase (trial, counted, rerun) has a list and a data folder H/data/PHASE with
out/EID.json          one row per episode, result or drop (dropped=1); written once, never changed
claims/EID.K.json     attempt K has been taken (host, pid, start time of the process)
claims/EID.K.end.json attempt K ended without a result: kind 'fault' (program fault) or 'cut' (process killed, server or card lost)
An episode has at most 2 faults (one retry) and at most 6 attempts; after that it is dropped. A policy that fails the task is a result, not a fault."""
import contextlib,csv,fcntl,hashlib,json,os,time
from pathlib import Path
S=Path(__file__).resolve().parent.parent;H=Path(os.environ['FIVE_HOME']).resolve();FAULTS,TRIES=2,6;HOST=os.uname()[1]
CAP,ELSEWHERE=12000,200                            # all episodes of the study; the builders ran 140+60 of them on original LIBERO, outside this folder
LIST=dict(trial=S/'analysis/lists/trial.csv',counted=S/'analysis/lists/counted.csv',rerun=S/'analysis/lists/rerun.csv')
POLICY={'Pi0.5':'pi05','OpenVLA-OFT-R':'oft-r','OpenVLA-OFT-S':'oft-s','X-VLA':'xvla','SmolVLA':'smolvla'}      # name of serve.sh
WEIGHTS={'Pi0.5':'weights/pi05','OpenVLA-OFT-R':'weights/openvla-oft','OpenVLA-OFT-S':'weights/oft-official','X-VLA':'weights/xvla','SmolVLA':'weights/smolvla-lerobot'}
digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def files(*tops,kinds=('.py','.sh','.tsv','.sha256')):return sorted(f for t in tops for f in (S/t).rglob('*') if f.is_file() and f.suffix in kinds and not {'__pycache__','up','results','out','check'}&set(f.relative_to(S).parts))
def tree(F):
    h=hashlib.sha256()
    for f in F:h.update(f.relative_to(S).as_posix().encode()+b'\0'+digest(f).encode()+b'\n')
    return h.hexdigest()
def code():
    """One hash over every program file that takes part in an episode: run/, env/ (with xfer/), policy/."""
    return tree(files('run','env','policy'))
def put(f,v):
    """Write a new file whole or raise FileExistsError."""
    f=Path(f);t=f.with_name(f'.{f.name}.{HOST}.{os.getpid()}.{time.time_ns()}.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=1,default=lambda x:x.tolist()))
    try:os.link(t,f)
    finally:t.unlink()
def rows(phase,first=0):
    with open(LIST[phase],newline='',encoding='utf8') as f:R=list(csv.DictReader(f))
    assert len({r['eid'] for r in R}) == len(R)
    if phase == 'rerun':
        # The public study completed only the first repeat block. Do not silently
        # turn the unexecuted Look and Restart plans into new experiments.
        assert len(R) == 600 and all(r['branch']=='none' for r in R[:200])
        R = R[:200]
    return R[:first] if first else R
def attempts():
    """Every attempt of every phase that was ever taken, cut and faulted ones too, plus the builders' episodes. This is what the limit of 12,000 counts."""
    return ELSEWHERE+sum(1 for p in LIST if (H/'data'/p/'claims').exists() for f in os.listdir(H/'data'/p/'claims') if f[0]!='.' and f.endswith('.json') and not f.endswith('.end.json'))
@contextlib.contextmanager
def room():
    """Yields whether one more attempt fits below the limit. Near the limit one worker at a time counts and takes."""
    if attempts()<CAP-40:yield True;return
    with open(H/'control/cap.lock','a') as f:fcntl.flock(f,fcntl.LOCK_EX);yield attempts()<CAP
def born(pid):
    """Start time of a living process, None if there is none (or only its remains)."""
    try:a=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    except OSError:return None
    return None if a[0]=='Z' else a[19]
def folder(phase):
    """The data folder. If it holds a seal, the seal must equal the present code and list."""
    d=H/'data'/phase;s={}
    if (d/'SEALED.json').exists():
        s=json.loads((d/'SEALED.json').read_text());assert s['phase']==phase and s['code']==code() and s['list']==digest(LIST[phase]),'the seal does not match code or list'
    for x in ('out','claims','trace','shot'):(d/x).mkdir(parents=True,exist_ok=True)
    return d,s
class Claims:
    def __init__(self,d):self.d=d
    def file(self,eid,k,end=False):return self.d/'claims'/f"{eid}.{k}{'.end' if end else ''}.json"
    def out(self,eid):return self.d/'out'/f'{eid}.json'
    def end(self,eid,k,kind,text):
        try:put(self.file(eid,k,True),dict(kind=kind,error=str(text)[-3000:],time=time.strftime('%F %T%z')))
        except FileExistsError:pass
    def take(self,r):
        """Number of the attempt, or None: done, dropped or running elsewhere."""
        eid=r['eid'];faults=0
        for k in range(1,TRIES+1):
            if self.out(eid).exists():return None
            p,e=self.file(eid,k),self.file(eid,k,True)
            if p.exists():
                if not e.exists():
                    c=json.loads(p.read_text())
                    if c['host']!=HOST or born(c['pid'])==c['born']:return None
                    if self.out(eid).exists():return None
                    self.end(eid,k,'cut','the process is gone')
                faults+=json.loads(e.read_text())['kind']=='fault';continue
            if faults>=FAULTS:break
            try:put(p,dict(host=HOST,pid=os.getpid(),born=born(os.getpid()),time=time.strftime('%F %T%z')))
            except FileExistsError:return None
            if self.out(eid).exists():self.end(eid,k,'cut','has a result already');return None
            return k
        try:put(self.out(eid),{**r,**{k:None for k in ('success','success_step','steps','step_cost','seconds','look_found','target_x','target_y','true_x','true_y')},'dropped':1,'reason':f'{faults} program faults','time':time.strftime('%F %T%z')})
        except FileExistsError:pass
        return None
