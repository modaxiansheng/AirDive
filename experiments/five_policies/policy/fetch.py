"""python3 fetch.py [FOLDER ...] : fetch the listed weights into $FIVE_HOME/weights and accept only bytes with the size and hash of files.tsv.
FOLDER: pi05 openvla-oft oft-official xvla smolvla-lerobot (default: all, 42 GB). X-VLA and SmolVLA also get their tokenizer files.
A stopped download goes on where it was. HF_ENDPOINT may name a mirror; the hashes stay those of the original repositories."""
import hashlib,os,subprocess,sys,time
from pathlib import Path
W=Path(os.environ['FIVE_HOME'])/'weights';SITE=os.environ.get('HF_ENDPOINT','https://huggingface.co').rstrip('/');bad=0
AUX={'xvla':'aux/bart-large','smolvla-lerobot':'aux/SmolVLM2-500M-Video-Instruct'};want=sys.argv[1:];want+=[AUX[x] for x in want if x in AUX]
def ok(p,size,h):
    if not p.exists() or p.stat().st_size!=size:return False
    a=hashlib.sha1(b'blob %d\0'%size) if h.startswith('git:') else hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<24),b''):a.update(b)
    return a.hexdigest()==h.replace('git:','')
L=[l.rstrip('\n').split('\t') for l in open(Path(__file__).with_name('files.tsv'))]
unknown=set(want)-{x[0] for x in L}
if unknown:sys.exit(f'unknown: {sorted(unknown)}')
for d,m,rev,f,size,h in L:
    if want and d not in want:continue
    size=int(size);p=W/d/f;p.parent.mkdir(parents=True,exist_ok=True)
    if ok(p,size,h):print('have',d,f,flush=True);continue
    q=p.with_name(p.name+'.part')
    for t in range(30):
        subprocess.run(['curl','-sL','--retry','3','--speed-limit','20000','--speed-time','60','-C','-','-o',str(q),f'{SITE}/{m}/resolve/{rev}/{f}'])
        if ok(q,size,h):q.rename(p);print(time.strftime('%T'),'ok',d,f,size,flush=True);break
        if q.exists() and q.stat().st_size>=size:q.unlink()
        time.sleep(5)
    else:bad+=1;print('FAILED',d,f,flush=True)
print('DONE bad',bad,flush=True);sys.exit(bool(bad))
