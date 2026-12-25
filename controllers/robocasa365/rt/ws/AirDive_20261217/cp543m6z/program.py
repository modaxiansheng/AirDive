"""The frozen program, version 3. Text in, one part out. No task name, seed, uid or score enters here.

manifest.json lists the parts in the order in which they are asked. The first part whose accepts(text) is true gets the episode; a
sentence nobody accepts is refused with zero steps. Every part lives in its own folder and is imported as a private package (loader.py),
so equal file names in different parts never meet. A part of interface 'views' is called as
    run(text, first, send, grab, budget[, judge])
with first = left RGB-D view plus proprioception, send(cmd,stage)->(done,state), grab(name,camera='left'|'right'|'wrist')->RGB-D view.
Interface 'host' (only version 1) gets the host object, because its drawer and mug skills need the environment handle."""
import hashlib,json,os,sys
from pathlib import Path
import loader
D=Path(__file__).resolve().parent
K=D.parent
MANIFEST=json.loads((D/'manifest.json').read_text())
PARTS=[loader.Part(D,e) for e in MANIFEST['parts']]
assert len({p.name for p in PARTS})==len(PARTS)
def verify():
    for p in PARTS:p.verify()
def hits(text):
    """Every part that would take the sentence, in order. Only the first one is used; the tests look at the rest."""
    if type(text)is not str or not text or len(text)>400:return []
    out=[]
    for p in PARTS:
        a=p.entry.accepts(text)
        if a:out.append((a if type(a)is str else p.name,p.name,p.interface))
    return out
def plan(text):
    """(label, part, interface) or None"""
    h=hits(text);return h[0]if h else None
def weights_meta(folder):
    have=[hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name for f in sorted(folder.glob('*json'))]
    have+=['%d %d %s'%(f.stat().st_size,int(f.stat().st_mtime),f.name) for f in sorted(folder.glob('*safetensors'))]
    return sorted(have)==sorted((K/'pairs194/weights.meta').read_text().splitlines())
def open_judge(part,out,record):
    """Frozen Qwen2.5-VL-3B in a second process on the same core, with the part's own names.py. It loads while the part already works."""
    folder=K.parent/'robotwin_20261216/checkpoints/Qwen2.5-VL-3B-Instruct'
    record['judge_weights_as_pinned']=weights_meta(folder)
    if not record['judge_weights_as_pinned']:raise RuntimeError('model files changed')
    wrap=[os.environ['RT_ENV']]if os.environ.get('RT_ENV')else[]          # the first server starts Python through its library wrapper
    return part.module('names').Local(sys.executable,wrap,str(part.root/'names.py'),str(folder),out+'.judge.log')
def run(host):
    """host owns the reset, the clock, the camera checks and the record. Returns the part's own report."""
    text=host.obs.instruction;_,name,_=plan(text);part=next(p for p in PARTS if p.name==name)
    if part.interface=='host':return part.entry.run(host)
    host.limit=part.views;judge=None
    try:
        if part.judge:judge=open_judge(part,host.out,host.record)
        a=(text,host.first(),host.send,host.grab_rgbd,host.env.max_steps)
        return part.entry.run(*a,judge=judge)if part.judge else part.entry.run(*a)
    finally:
        if judge is not None:host.record['judge']=judge.log;judge.close()
