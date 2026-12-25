"""Started by py.sh in place of names.py when JUDGE_SOCK is set. Questions are stateless, so after a lost connection the same question is sent again.
Exit 9 before any output (server has another names.py, or none answers for 150 s): py.sh then loads the model in this process as on the first server."""
import hashlib,os,socket,sys,time
digest=hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()
def connect():
    end=time.time()+150
    while True:
        try:
            s=socket.socket(socket.AF_UNIX);s.connect(os.environ['JUDGE_SOCK']);f=s.makefile('rw');f.write(digest+'\n');f.flush();l=f.readline()
            if'other'in l:return None,l
            if'ready'in l:return f,l
        except OSError:pass
        if time.time()>end:return None,''
        time.sleep(1)
f,l=connect()
if f is None:print('no shared judge for this file',repr(l),file=sys.stderr,flush=True);os._exit(9)
sys.stdout.write(l);sys.stdout.flush()
for q in sys.stdin:
    for k in range(4):
        try:
            f.write(q);f.flush();a=f.readline()
            if a:break
        except(OSError,ValueError):pass
        print('asked again',k,file=sys.stderr,flush=True);f,_=connect()
        if f is None:os._exit(8)
    else:os._exit(8)
    sys.stdout.write(a);sys.stdout.flush()
