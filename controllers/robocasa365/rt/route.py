"""route.py of the sealed packages for this folder: transient MJCF XML goes to a private folder, scene paths and assets stay unchanged.
Text changes, digests and checks are those of the package; only the root folder differs."""
from pathlib import Path
import hashlib,importlib.abc,importlib.machinery,importlib.util,json,os,re,sys
R=(Path(os.environ['CASA'])/'src').resolve();O=R/'robocasa/robocasa/models';ASSETS=O/'assets/objects'
MODULES={
 'robocasa.models.objects.objects':(O/'objects/objects.py','2f09e332ff854aaaf39999c090f025de9a414cbbfd0d1dfc0fca1fee97da59e2',{
  'f = open(new_xml_path, "w")':'f = open(_route_out(new_xml_path, xml_path), "x")',
  'if os.path.exists(new_xml_path):':'if os.path.exists(_route_in(new_xml_path)):',
  'os.remove(new_xml_path)':'_route_clean(new_xml_path)'}),
 'robosuite.models.base':(R/'robosuite/robosuite/models/base.py','5bc7f3d8ca37ad1ff747942885981748d57717f269808cd194164f7b41c31a07',{'self.tree = ET.parse(fname)':'self.tree = ET.parse(_route_in(fname))'}),
 # overlay537.py of the package: set order of the counter geoms made stable
 'robocasa.models.fixtures.counter':(O/'fixtures/counter.py','77f992d01aa1ae5f21ed7f170d0aab9c303c32148f4b427651c04912be8ce68a',{'list(set(valid_geoms))':'list(dict.fromkeys(valid_geoms))'})}
COUNTER='cc72124e9d05b39f0f50617c9f94ed5abe73ab6205636eb42ea367dfda521a74'      # digest of the changed counter.py, checked on the first server for every receipt
digest=lambda s:hashlib.sha256(s).hexdigest()
def sha(p):return digest(Path(p).read_bytes())
class Routes(importlib.abc.MetaPathFinder,importlib.abc.Loader):
    def __init__(self,slot):
        self.slot=slot;self.files={};self.sources={};self.routes=[];self.loaded={}
        assert __debug__ and sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']==''and os.environ['PYTHONHASHSEED']=='0'
        assert all(n not in sys.modules and sha(f)==pin for n,(f,pin,_)in MODULES.items());slot.mkdir(exist_ok=False)
    def find_spec(self,name,path,target=None):
        if name not in MODULES:return None
        o=importlib.machinery.PathFinder.find_spec(name,path);assert Path(o.origin).resolve()==MODULES[name][0]and name not in self.loaded
        return importlib.util.spec_from_file_location(name,str(MODULES[name][0]),loader=self)
    def create_module(self,spec):return None
    def exec_module(self,module):
        n=module.__name__;p,pin,changes=MODULES[n];raw=p.read_bytes();assert n not in self.loaded and digest(raw)==pin
        for a,b in changes.items():
            assert raw.count(a.encode())==1;raw=raw.replace(a.encode(),b.encode())
        self.loaded[n]=[pin,digest(raw)];module.__dict__.update(_route_out=self.write,_route_in=self.read,_route_clean=self.clean)
        exec(compile(raw,str(p),'exec',dont_inherit=True),module.__dict__)
    def write(self,logical,original):
        src,p=Path(original),Path(logical)
        assert src.parent==p.parent and ASSETS in src.resolve().parents and src.is_file()
        assert re.fullmatch(r'[0-9_]+\.xml',p.name)and not p.exists()and logical not in self.files
        dst=self.slot/(str(len(self.routes))+'.xml');self.sources[str(src)]=sha(src);self.files[logical]=(dst,src);return dst
    def read(self,name):return self.files[name][0]if name in self.files else name
    def clean(self,name):
        dst,src=self.files.pop(name);assert dst.parent==self.slot and not Path(name).exists()
        self.routes.append([str(src.relative_to(ASSETS)),self.sources[str(src)],sha(dst)]);dst.unlink()
    def done(self):
        assert not self.files and not list(self.slot.iterdir())and self.loaded.keys()==MODULES.keys()
        assert all(sha(MODULES[k][0])==v[0]for k,v in self.loaded.items())and all(sha(k)==v for k,v in self.sources.items())
        assert self.loaded['robocasa.models.fixtures.counter'][1]==COUNTER
        return dict(readback=True,modules=self.loaded,transient=self.routes)
