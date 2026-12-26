"""Shared protocol between simulator workers and one policy server (see ../README.md).
Transport: multiprocessing.connection over a unix socket; the bytes are JSON plus raw arrays (no pickle, so numpy versions may differ).
Client:  c=proto.Client(sock); c.ask({'op':'info'}); c.ask(proto.act(episode,seed,call,instruction,obs)) -> {'actions','mode',...}
Server:  proto.serve(policy,info,sock) with policy.act(request)->(actions[n,7],mode) and policy.reset()."""
import hashlib,json,os,random,struct,sys,time,traceback
from multiprocessing.connection import Client as _connect,Listener,wait,AuthenticationError
from pathlib import Path
import numpy as np

def pack(m):
    A=[]
    def enc(x):
        if isinstance(x,np.ndarray):A.append(np.ascontiguousarray(x));return {'__array__':[len(A)-1,x.dtype.str,list(x.shape)]}
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,dict):return {str(k):enc(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [enc(v) for v in x]
        return x
    h=json.dumps(enc(m)).encode();return struct.pack('<I',len(h))+h+b''.join(a.tobytes() for a in A)
def unpack(b):
    n,=struct.unpack_from('<I',b);at=[4+n];A={}
    def dec(x):
        if isinstance(x,list):return [dec(v) for v in x]
        if isinstance(x,dict):
            if '__array__' in x:
                i,t,s=x['__array__'];d=np.dtype(t);k=int(np.prod(s,dtype=int));assert i==len(A) and d.kind in 'fiub'
                A[i]=np.frombuffer(b,d,k,at[0]).reshape(s).copy();at[0]+=k*d.itemsize;return A[i]
            return {k:dec(v) for k,v in x.items()}
        return x
    return dec(json.loads(b[4:4+n]))

class _Short:
    """Unix socket names end at 107 bytes and our folder names are longer: go through the open folder."""
    def __init__(s,path):s.p=Path(path)
    def __enter__(s):s.fd=os.open(s.p.parent,os.O_RDONLY|os.O_DIRECTORY);return f'/proc/self/fd/{s.fd}/{s.p.name}'
    def __exit__(s,*a):os.close(s.fd)
keyfile=lambda path:Path(str(path)+'.key')

class Client:
    def __init__(s,path,wait_s=600):
        t=time.time()
        while 1:
            try:
                with _Short(path) as a:s.c=_connect(a,'AF_UNIX',authkey=keyfile(path).read_bytes());return
            except (OSError,EOFError):
                if time.time()-t>wait_s:raise
                time.sleep(1)
    def ask(s,m,timeout=600):
        s.c.send_bytes(pack(m))
        if not s.c.poll(timeout):raise TimeoutError('policy server')
        r=unpack(s.c.recv_bytes())
        if 'error' in r:raise RuntimeError('policy server: '+r['error'])
        return r
    def close(s):s.c.close()

def act(episode,seed,call,instruction,obs):
    """Request from a raw robosuite observation dictionary (pictures not flipped)."""
    return dict(op='act',episode=str(episode),seed=int(seed),call=int(call),instruction=str(instruction),agentview=np.asarray(obs['agentview_image']),wrist=np.asarray(obs['robot0_eye_in_hand_image']),
                eef_pos=np.asarray(obs['robot0_eef_pos'],dtype=np.float64),eef_quat=np.asarray(obs['robot0_eef_quat'],dtype=np.float64),gripper_qpos=np.asarray(obs['robot0_gripper_qpos'],dtype=np.float64))
def check(r):
    for k in ('agentview','wrist'):assert isinstance(r[k],np.ndarray) and r[k].shape==(256,256,3) and r[k].dtype==np.uint8,k
    for k,n in (('eef_pos',3),('eef_quat',4),('gripper_qpos',2)):r[k]=np.asarray(r[k],dtype=np.float64);assert r[k].shape==(n,) and np.isfinite(r[k]).all(),k
    assert r['instruction'].strip() and r['call']>=0 and r['seed']>=0
def seed(s,call):
    """Every call draws from its own stream. Call 0 uses the seed itself, as the last study did."""
    v=int(s) if call==0 else int.from_bytes(hashlib.sha256(f'{int(s)}:{int(call)}'.encode()).digest()[:4],'little')
    import torch;torch.manual_seed(v);torch.cuda.manual_seed_all(v);np.random.seed(v%2**32);random.seed(v);return v

def weights(folder):
    """One hash over names and bytes of a weight folder; kept beside the weights while sizes and times do not change."""
    folder=Path(folder).resolve();F=[f for f in sorted(folder.rglob('*')) if f.is_file() and not f.name.endswith('.part') and '.cache' not in f.parts and f.name!='.verified']
    stamp=[[f.relative_to(folder).as_posix(),f.stat().st_size,f.stat().st_mtime_ns] for f in F];c=Path(os.environ['FIVE_HOME'])/'control'/f'sha-{folder.name}.json';c.parent.mkdir(exist_ok=True)
    if c.exists() and (o:=json.loads(c.read_text()))['stamp']==stamp:return o['sha']
    H=hashlib.sha256()
    for f in F:
        h=hashlib.sha256()
        with open(f,'rb') as g:
            for b in iter(lambda:g.read(1<<24),b''):h.update(b)
        H.update(f'{h.hexdigest()}  {f.relative_to(folder).as_posix()}\n'.encode())
    c.write_text(json.dumps(dict(sha=H.hexdigest(),stamp=stamp)));return H.hexdigest()

def serve(policy,info,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);key=os.urandom(24).hex().encode()
    keyfile(path).unlink(missing_ok=True);path.unlink(missing_ok=True)
    fd=os.open(keyfile(path),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.write(fd,key);os.close(fd)
    with _Short(path) as a:L=Listener(a,'AF_UNIX',backlog=128,authkey=key)
    s=L._listener._socket;C=[];n=0;busy=0.;last={}
    print('READY',json.dumps(info,default=str),flush=True)
    while 1:
        for c in wait([s]+C,5):
            if c is s:
                try:C.append(L.accept())
                except (AuthenticationError,EOFError,OSError) as e:print('refused',repr(e),flush=True)
                continue
            try:m=unpack(c.recv_bytes())
            except (EOFError,OSError):C.remove(c);last.pop(id(c),None);c.close();continue
            try:
                if m['op']=='info':r={**info,'calls':n,'busy_s':round(busy,2),'workers':len(C)}
                elif m['op']=='act':
                    check(m);t=time.perf_counter()
                    if m['call']==0 or last.get(id(c))!=m['episode']:policy.reset();last[id(c)]=m['episode']
                    seed(m['seed'],m['call']);x,mode=policy.act(m);x=np.asarray(x,dtype=np.float32)
                    assert x.ndim==2 and x.shape[1]==7 and np.isfinite(x).all() and mode in ('delta','absolute')
                    d=time.perf_counter()-t;busy+=d;n+=1;r=dict(actions=x,mode=mode,seconds=d)
                    if n%200==0:print(time.strftime('%T'),'calls',n,'busy',round(busy,1),'mean',round(busy/n,3),'workers',len(C),flush=True)
                else:raise ValueError('unknown op')
            except Exception as e:
                r={'error':repr(e)};traceback.print_exc()
                if 'CUDA' in repr(e):
                    try:c.send_bytes(pack(r))
                    finally:sys.exit('card fault: the server ends')
            try:c.send_bytes(pack(r))
            except OSError:C.remove(c);last.pop(id(c),None);c.close()
