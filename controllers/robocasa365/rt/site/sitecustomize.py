"""Child processes use the same wrapper; ctypes finds only the shipped libraries; no network from any Python here (same audit hook as pairs194/offline)."""
import ctypes.util,os,re,socket,sys
sys.executable=os.environ['RT']+'/py.sh'
_dirs=os.environ['RT_LIBS'].split(':')
def find_library(name):
    pat=re.compile(r'lib'+re.escape(name)+r'\.so(\.[0-9.]+)?$')
    for d in _dirs:
        c=sorted(f for f in os.listdir(d)if pat.match(f))
        if c:return c[0]
    return None
ctypes.util.find_library=find_library
def offline(event,args):
    if event in{'socket.connect','socket.sendto'}and args[0].family in(socket.AF_INET,socket.AF_INET6):raise PermissionError('offline CPU trial')
sys.addaudithook(offline)
