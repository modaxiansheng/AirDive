"""Inside an existing unprivileged bwrap device namespace. Refuse non-unique CUDA devices."""
import os,sys,runpy,ctypes as C,importlib.util,hashlib
from pathlib import Path
from uuid import UUID
D=Path(__file__).resolve().parent
A=D.parent
gpu=os.environ['AIRDIVE_DEVICE']
pci=os.environ['RT400_PCI']
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==gpu
dev=[p.name for p in Path('/dev').glob('nvidia[0-9]*')]
assert dev==['nvidia'+os.environ['RT400_INDEX']],dev
lib=C.CDLL('libcuda.so.1')
cu_count,cu_dev=C.c_int(),C.c_int()
id_bytes=C.create_string_buffer(16)
bus=C.create_string_buffer(32)
assert lib.cuInit(0)==0
assert lib.cuDeviceGetCount(C.byref(cu_count))==0 and cu_count.value==1
assert lib.cuDeviceGet(C.byref(cu_dev),0)==0
assert lib.cuDeviceGetUuid(id_bytes,cu_dev)==0
assert lib.cuDeviceGetPCIBusId(bus,len(bus),cu_dev)==0
assert UUID(bytes=id_bytes.raw)==UUID(gpu[4:])
assert bus.value.decode().lower()==pci[-12:].lower(),(bus.value,pci)
print('CUDA_OK',gpu,bus.value.decode(),dev,flush=True)
spec=importlib.util.spec_from_file_location('pin400',D/'pin.py')
pin=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pin)
pin.PCI=pci;pin.GPU=gpu
pin.bind()
if sys.argv[1]=='--screen':
    sys.path.insert(0,str(A));sys.path.insert(0,str(D))
    import screen763
    screen763.main(sys.argv[2],sys.argv[sys.argv.index('--output')+1])
else:
    assert sys.argv[1]=='--jobs'
    sys.path.insert(0,str(A))
    arm=os.environ['RT400_ARM']
    expected={'F':'b83231ef1306751d89836f5a5f490cb659a670c04657294f9e2b38b558d5944e'}
    assert arm in expected
    source=D/('twin_'+arm+'.py')
    assert pin.digest(source)==expected[arm]
    assert arm=='F'
    sys.path.insert(0,str(D))
    import entry676 as skill
    import fixes763
    # Robot files are read once per process, like the network weights, before any observation exists.
    base=fixes763.build(skill)
    def wrapped(env,obs,*args,**kwargs):
        import numpy as np
        from time import perf_counter
        t=perf_counter()
        # From here the start is spent: the scheduler never runs it again.
        with (Path(sys.argv[sys.argv.index('--output')+1]).parent/'observed').open('x')as f:
            f.write(str(__import__('time').time()));f.flush();os.fsync(f.fileno())
        jobs=Path(sys.argv[sys.argv.index('--jobs')+1])
        import json
        job=json.loads(jobs.read_bytes())
        assert env.seed==job['seed'] and env.config==job['config'] and env.task==job['task']
        assert env.steps==0 and obs.instruction.strip() and env.expert==job['expert_check']
        if env.expert:assert env.language_source=='unseen'
        else:assert obs.instruction==job['instruction'] and env.language_source=='custom'
        assert env._env.get_instruction()==obs.instruction
        imgs={k:np.array(getattr(obs.camera,k),copy=True)for k in ('rgb','depth','K','T')}
        imgs.update(table_z=np.asarray(obs.table_z),instruction=np.asarray(obs.instruction))
        for k,q in sorted(obs.arms.items()):imgs[k]=np.r_[q.xyz,q.opening]
        h=hashlib.sha256()
        for k,q in sorted(imgs.items()):
            h.update(str((k,str(q.dtype),q.shape)).encode())
            h.update(q.tobytes())
        destination=Path(sys.argv[sys.argv.index('--output')+1]).parent/('initial-'+h.hexdigest()+'.npz')
        if not destination.exists():
            with destination.open('xb')as f:np.savez_compressed(f,**imgs)
        cost=(perf_counter()-t)*1000
        rec=base(env,obs,*args,**kwargs)
        rec['merge763']=dict(order=['dual743','rel752','fixes763','entry676'],**{k:pin.digest(D/(k+'.py'))for k in('dual743','rel752','fixes763')},switches=pin.digest(D/'fixes.json'))
        rec['input_410']=dict(sha=h.hexdigest(),archive=pin.digest(destination),ms=cost)
        return rec
    skill.rollout=wrapped
    skill.main()
