"""Private AF_UNIX transport to upstream LocalSam3 in a separate Python environment."""
from pathlib import Path
import hashlib, importlib.util, json, os, socket, struct, subprocess, sys, threading, time, zipfile
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
PYTHON = Path(os.environ.get('AIRDIVE_SAM3_PYTHON', sys.executable))
WEIGHTS = Path(os.environ.get('AIRDIVE_SAM3_WEIGHTS', 'checkpoints/sam3.pt')).absolute()
HOST = HERE/'pyrualean/hosts/sam3_local.py'
PIN = 'b33d89de366930daafb7cf789155101a4d41cb3f1f526e809989c6c0ea74629c'

def upstream(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PIN:
        raise RuntimeError('Unverified PyRUA-Lean SAM3 host')
    spec=importlib.util.spec_from_file_location('sam254_upstream',path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module

def check_weights():
    if WEIGHTS.stat().st_size!=3450062241:
        raise RuntimeError('Unexpected SAM3 checkpoint size')
    with zipfile.ZipFile(WEIGHTS) as archive:
        if len(archive.namelist())!=1471 or 'sam3/data.pkl' not in archive.namelist():
            raise RuntimeError('Incomplete local checkpoint index')

def read(s,n):
    buf=bytearray(n)
    mv=memoryview(buf)
    while mv:
        got=s.recv_into(mv)
        if not got: raise EOFError('SAM3 child channel closed')
        mv=mv[got:]
    return buf

def send(s,meta,blob=b''):
    h=json.dumps(meta,allow_nan=False,separators=(',',':')).encode()
    s.sendall(struct.pack('!II',len(h),len(blob))+h)
    if len(blob): s.sendall(blob)

def recv(s):
    a,b=struct.unpack('!II',read(s,8))
    if not 1<=a<=16384 or b>3*4096**2: raise RuntimeError('Unexpected response length')
    meta=json.loads(read(s,a))
    if 'error' in meta: raise RuntimeError('SAM3 worker: '+meta['error'])
    return meta,read(s,b)

def pack(result):
    return (dict(found=result.found,score=result.score,box=result.box,reason=result.reason),
            np.packbits(result.mask).tobytes() if result.found else b'')

def unpack(meta,blob,h,w):
    if len(blob)!=((h*w+7)//8 if meta['found'] else 0):
        raise ValueError('Bad segmentation payload')
    mask=np.unpackbits(np.frombuffer(blob,np.uint8),count=h*w).reshape(h,w).astype(bool) if blob else None
    if mask is not None and not mask.any(): raise ValueError('Empty positive mask')
    return SimpleNamespace(mask=mask,**meta)

def worker(fd,path):
    with socket.socket(fileno=fd) as s:
        try:
            u=upstream(Path(path))
            check_weights()
            import torch
            torch.set_num_threads(1)
            if torch.cuda.device_count()!=1: raise RuntimeError('Expected exactly one allocated CUDA device')
            engine=u.LocalSam3(checkpoint=str(WEIGHTS))
            sys.path.insert(0,str(HERE))
            from stage_cache import install_images
            clear,stats=install_images(engine,u)
            # Compile the prompt heads once per long-running model process.
            # Use no task image or task text. Clear all image-dependent state.
            cold=time.monotonic()
            with torch.inference_mode():
                blank=np.zeros((480,640,3),dtype=np.uint8)
                engine.segment(blank,text_prompt="object",point=None,min_score=0.2)
                engine.segment(blank,text_prompt=None,point=[240,320],min_score=0.0)
                torch.cuda.synchronize()
                clear()
            send(s,dict(ready=True,warmup_s=time.monotonic()-cold,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
                        allocated_mib=round(torch.cuda.memory_allocated()/2**20)))
            while True:
                try: p,blob=recv(s)
                except EOFError: return
                if p.get('close'): return
                if p.get('reset_features'):
                    clear();send(s,dict(reset=True));continue
                if p.get('stats_features'):
                    send(s,stats);continue
                h,w=p['shape']
                img=np.frombuffer(blob,np.uint8).reshape(h,w,3)
                with torch.inference_mode():
                    res=engine.segment(img,text_prompt=p['text'],point=p['point'],min_score=p['threshold'])
                if res.found and res.mask.shape!=(h,w): raise RuntimeError('Wrong native mask size')
                send(s,*pack(res))
        except Exception as e:
            try: send(s,dict(error=type(e).__name__+': '+str(e)[:300]))
            except OSError: pass
            raise

class Sam3Pipe:
    def __init__(self, *, host=HOST, python=PYTHON, startup=180, timeout=45):
        self.lock=threading.Lock()
        self.calls=self.hits=0
        self.elapsed=0.
        device=os.environ.get('CUDA_VISIBLE_DEVICES',os.environ.get('AIRDIVE_DEVICE',''))
        if not device or ',' in device or device in ('-1','none','all'):
            raise RuntimeError('Pass a single assigned CUDA_VISIBLE_DEVICES or AIRDIVE_DEVICE')
        check_weights()
        child_env={k:os.environ[k] for k in ('PATH','HOME','TMPDIR','XDG_CACHE_HOME','LD_LIBRARY_PATH',
                   'TORCH_HOME','CUDA_DEVICE_ORDER','NVIDIA_VISIBLE_DEVICES') if k in os.environ}
        child_env.update(CUDA_VISIBLE_DEVICES=device, AIRDIVE_SAM3_WEIGHTS=str(WEIGHTS), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                         HF_HUB_DISABLE_TELEMETRY='1', OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                         OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
        self.sock,child=socket.socketpair()
        self.proc=None
        start=time.monotonic()
        try:
            with child:
                self.proc=subprocess.Popen([str(python),'-IBu',str(Path(__file__).resolve()),str(child.fileno()),str(Path(host).resolve())],
                    pass_fds=(child.fileno(),),env=child_env,stdin=subprocess.DEVNULL,stdout=sys.stderr)
            self.sock.settimeout(startup)
            self.info,_=recv(self.sock)
            if not self.info.get('ready'): raise RuntimeError('No SAM3 start receipt')
            self.info['startup_s']=time.monotonic()-start
            self.sock.settimeout(timeout)
        except BaseException:
            self.close()
            raise

    def segment(self,image,text_prompt=None,min_score=.2,*,point=None):
        img=np.asarray(image)
        if img.ndim!=3 or img.shape[2] not in (3,4) or img.dtype!=np.uint8: raise ValueError('Expected RGB uint8')
        h,w=img.shape[:2]
        if not (0<h<=4096 and 0<w<=4096 and 0<=float(min_score)<=1): raise ValueError('Shape/threshold')
        if (point is None)==(text_prompt is None): raise ValueError('Supply exactly one prompt')
        if point is not None:
            point=list(map(int,point))
            if len(point)!=2 or not(0<=point[0]<h and 0<=point[1]<w): raise ValueError('Invalid point')
        elif not isinstance(text_prompt,str) or not text_prompt.strip() or len(text_prompt)>1024:
            raise ValueError('Invalid text')
        with self.lock:
            start=time.monotonic()
            try:
                send(self.sock,dict(text=text_prompt,point=point,threshold=float(min_score),shape=[h,w]),img[:,:,:3].tobytes())
                res=unpack(*recv(self.sock),h,w)
            except BaseException:
                self.close()
                raise
            self.calls+=1
            self.hits+=int(res.found)
            self.elapsed+=time.monotonic()-start
            return res

    def close(self):
        self.sock.close()
        if self.proc is not None:
            try: self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try: self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired: self.proc.kill();self.proc.wait()
            self.proc=None
    def __enter__(self): return self
    def __exit__(self,*_): self.close()

if __name__=='__main__': worker(int(sys.argv[1]),sys.argv[2])
