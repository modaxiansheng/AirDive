"""Episode list, claims, seal check, atomic results. Shared by vla.py and geo.py (no simulator import here)."""
import csv,hashlib,json,os,time
from pathlib import Path
RUN=Path(__file__).resolve().parent
STALE=1200     # a claim without a sign of life for 20 minutes counts as a cut attempt
digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def code():
    """One hash over every file of run/ and xfer/ (names and bytes)."""
    h=hashlib.sha256()
    for top in (RUN,RUN.parent/'xfer'):
        for f in sorted(top.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts and f.name!='.config_lock':h.update(f.relative_to(top.parent).as_posix().encode()+b'\0'+f.read_bytes())
    return h.hexdigest()
CODE=code()
def scene(m):
    """Placement of the furniture (bodies fixed to the world), to compare scenes between policies."""
    return {m.body_id2name(i):[round(float(x),6) for x in m.body_pos[i]] for i in range(m.nbody) if m.body_parentid[i]==0 and m.body_dofnum[i]==0 and m.body_id2name(i) not in ('world',None)}
def put(f,v):
    f=Path(f);t=f.with_name(f'.{f.name}.{os.uname()[1]}.{os.getpid()}.tmp')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=1,default=lambda x:x.tolist()))
    try:os.link(t,f)
    finally:t.unlink()
def rows(path):
    R=list(csv.DictReader(open(path,encoding='utf8')))
    for r in R:
        for k in ('task','start','env_seed','rep','policy_seed','limit'):r[k]=int(r[k])
    assert len({r['eid'] for r in R})==len(R);return R
class Data:
    def __init__(self,root,listing):
        self.root=Path(root);self.list=Path(listing)
        for d in 'out trace shot claims drop'.split():(self.root/d).mkdir(parents=True,exist_ok=True)
        if not (self.root/'SMOKE').exists():     # only a folder marked SMOKE may run without the seal
            s=json.loads((self.root/'SEALED.json').read_text());assert s['code']==CODE and s['list']==digest(self.list),'seal does not match'
    def claim(self,eid):
        """Attempt number, or None if done, dropped or running elsewhere. At most two attempts."""
        if (self.root/'out'/f'{eid}.json').exists() or (self.root/'drop'/f'{eid}.json').exists():return None
        for k in (1,2):
            p=self.root/'claims'/f'{eid}.{k}.json';e=self.root/'claims'/f'{eid}.{k}.error.json'
            try:put(p,dict(host=os.uname()[1],pid=os.getpid(),time=time.strftime('%F %T%z')));self.live=p;return k
            except FileExistsError:
                if e.exists():continue
                try:quiet=time.time()-p.stat().st_mtime
                except FileNotFoundError:continue
                if quiet<STALE:return None
                try:put(e,dict(error='attempt was cut off'))
                except FileExistsError:pass
        if (self.root/'claims'/f'{eid}.2.error.json').exists():
            try:put(self.root/'drop'/f'{eid}.json',dict(eid=eid,reason='two failed attempts'))
            except FileExistsError:pass
        return None
    def beat(self):os.utime(self.live)
    def fail(self,eid,k,text):
        """A program or simulator fault, never a policy failure."""
        put(self.root/'claims'/f'{eid}.{k}.error.json',dict(error=text))
    def done(self,eid,rec):put(self.root/'out'/f'{eid}.json',rec)
