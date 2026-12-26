"""assets.py ZIP PATHS.txt.xz OUT : take from a previously verified official assets.zip the files that LIBERO-Plus variants use."""
import lzma,sys,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
zp,out=sys.argv[1],Path(sys.argv[3]);K=lzma.open(sys.argv[2],'rt').read().strip().split('\n')
names={n.split('LIBERO-plus-0/',1)[1]:n for n in zipfile.ZipFile(zp).namelist() if 'LIBERO-plus-0/' in n and not n.endswith('/')}
def part(keys):
    z=zipfile.ZipFile(zp);n=0;miss=[]
    for k in keys:
        f=out/k;a=names.get(k.split('libero/libero/',1)[1])
        if a is None:miss.append(k);continue
        if f.exists() and f.stat().st_size==z.getinfo(a).file_size:continue
        b=z.read(a);f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b);n+=1
    return n,miss
W=24
with ThreadPoolExecutor(W) as p:R=list(p.map(part,[K[i::W] for i in range(W)]))
miss=[m for _,x in R for m in x];print('needed',len(K),'written',sum(n for n,_ in R),'not in the archive',len(miss),miss[:10])
assert not [m for m in miss if not (out/m).exists()]
