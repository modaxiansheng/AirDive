import csv,json,hashlib,os
from pathlib import Path
C=Path(__file__).resolve().parent
H=Path(os.environ['XFER_DATA']).resolve()   # inputs/ score/ vision/ out/ claims/ of one batch on one machine
read=lambda p:json.loads(p.read_text())
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def put(f,v):
    """Exclusive and atomic: a cut session never leaves half a file."""
    t=f.with_name(f.name+f'.{os.uname()[1]}.{os.getpid()}.tmp')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.tolist()))
    try:os.link(t,f)
    finally:t.unlink()
