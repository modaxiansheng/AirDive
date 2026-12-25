"""One private package per part. The files of a part stay byte for byte as they were measured and keep their short import names:
inside a part `import see` always means that part's own see.py. This is done with an own __import__ in each module's builtins, not with sys.path,
so two parts may both contain see.py, plan.py, arm.py and be loaded in the same process."""
import builtins,hashlib,importlib,importlib.util,sys,types
from pathlib import Path
HERE=Path(__file__).resolve().parent
HOST={p.stem for p in HERE.glob('*.py')}          # host files; a part must bring its own copy instead of picking these up by accident
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Part:
    def __init__(self,root,e):
        self.name,self.interface,self.pin=e['name'],e['interface'],e['pin'];self.judge,self.views=bool(e.get('judge')),int(e.get('views',100))
        assert self.name.isidentifier() and self.interface in('views','host')
        self.root=(Path(root)/'parts'/e['folder']).resolve();assert self.root.is_dir() and self.root.parent==Path(root).resolve()/'parts'
        self.own={f.stem for f in self.root.glob('*.py')};self.package='part_'+self.name
        if self.interface=='host':self.own=set()                              # version 1 isolates its own workers; it gets the process for itself
        m=types.ModuleType(self.package);m.__path__=[str(self.root)];assert self.package not in sys.modules;sys.modules[self.package]=m
        self.kit=dict(vars(builtins),__import__=self._import);self._entry=e['entry']
        self.importlib=types.ModuleType('importlib');self.importlib.__dict__.update({k:v for k,v in vars(importlib).items()if not k.startswith('__')},import_module=self._by_name)
        self.entry=self.module(self._entry)
    def verify(self):
        f=self.root/'files.sha256'
        if sha(f)!=self.pin:raise ValueError('part %s changed'%self.name)
        rows=[l.split('  ',1)for l in f.read_text().splitlines()]
        have={str(p.relative_to(self.root))for p in self.root.rglob('*')if p.is_file()and p!=f}
        if have!={n for _,n in rows}:raise ValueError('part %s has other files: %s'%(self.name,sorted(have^{n for _,n in rows})[:4]))
        for d,n in rows:
            if (self.root/n).is_symlink()or sha(self.root/n)!=d:raise ValueError('%s/%s'%(self.name,n))
    def module(self,name):
        full=self.package+'.'+name;m=sys.modules.get(full)
        if m is not None:return m
        spec=importlib.util.spec_from_file_location(full,self.root/(name+'.py'));m=importlib.util.module_from_spec(spec)
        if self.interface=='views':m.__dict__['__builtins__']=self.kit
        sys.modules[full]=m
        try:spec.loader.exec_module(m)
        except BaseException:del sys.modules[full];raise
        return m
    def _by_name(self,name,package=None):
        return self.module(name)if name in self.own else self._import(name,fromlist=('*',))
    def _import(self,name,globals=None,locals=None,fromlist=(),level=0):
        top=name.split('.')[0]
        if level==0:
            if top in self.own:
                if '.'in name:raise ImportError('no packages inside a part: '+name)
                return self.module(name)
            if name=='importlib':return self.importlib
            if top in HOST:raise ImportError('part %s asks for the host file %s'%(self.name,name))
        return builtins.__import__(name,globals,locals,fromlist or(),level)
