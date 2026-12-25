"""Text-only dispatch for the sealed, per-reset simulation workers.

Each qualified worker must run in a fresh Python process. The instruction is
the only routing input. The host owns camera readback and timing. It does
not pass a seed, scene label or simulator success flag to the selector.
"""
import hashlib,importlib,sys,re
from pathlib import Path

HERE=Path(__file__).resolve().parent
E=HERE.parents[2]
PILOT=HERE.parent/'pilot7'
GROUP=E/'casa/fixed543'
HORIZONS={'refrigerator':900,'oven':450,'mug':600,'cabinet':1050,
          'drawer':750,'mixer':450,'rack':450,'stove':750,
          'microwave':450,'faucet':600,'rinse':1350,'shelf':750,'board':1200}
_LOCKS={
    PILOT/'skills.sha256':'a36127570baef24849101334166d9362e8e3b68339f2380f35eaa9bf776b98d6',
    GROUP/'frozen.sha256':'e6b24e93423d1d9d2fd2c78ff099ee2f92c6cab0687f197d470580e0f23317a6',
}

def verify():
    for f,expect in _LOCKS.items():
        if f.is_symlink() or hashlib.sha256(f.read_bytes()).hexdigest()!=expect:raise ValueError(f.name)
        if f.suffix!='.sha256':continue
        for line in f.read_text().splitlines():
            digest,name=line.split('  ',1)
            p=f.parent/name
            if p.is_symlink() or not p.resolve().is_relative_to(f.parent) or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
                raise ValueError(name)

def select(text):
    if type(text)is not str or not text or len(text)>220:return None
    labels=[_base(text),_pair(text),_supplement(text)]
    hits=[a for a in labels if a is not None]
    return hits[0] if len(hits)==1 else None

def _load(root,name):
    f=root/(name+'.py')
    if not f.exists():f=root/name/'__init__.py'
    if name in sys.modules and Path(sys.modules[name].__file__).resolve()!=f:
        raise RuntimeError('a new worker is required')
    sys.path.insert(0,str(root))
    module=importlib.import_module(name)
    if Path(module.__file__).resolve()!=f:raise RuntimeError('unexpected import')
    return module

class Worker:
    """One reset. The original host remains responsible for its own horizon and stop checks."""
    def __init__(self,*,mug_stack_path=None):
        verify()
        self._claimed=False
        self._mug=mug_stack_path
    def run(self,text,budget,*,simulator=False,checked=False,frame=None,send=None,grab=None,
            mug_environment=None,mug_observation=None,mug_planner=None):
        if self._claimed:raise RuntimeError('worker already used')
        label=select(text)
        def reject(cause):
            return {'routed_skill':label,'issued':False,'reason':cause}
        if not label:return reject('unmatched instruction')
        if type(budget)is not int or budget!=HORIZONS[label]:return reject('wrong horizon')
        if simulator is not True or checked is not True:return reject('unverified simulator reset')
        self._claimed=True
        if label=='mug':
            if self._mug is None or mug_environment is None or mug_observation is None or mug_planner is None:
                return reject('missing native mug bindings')
            if text!=mug_observation.instruction or mug_environment.max_steps!=budget:return reject('reset mismatch')
            fc=_load(GROUP.parent,'fixed543')
            if fc.route(text)!=label:raise ValueError('route mismatch')
            stack=fc.bind_mug(self._mug)
            result=fc.run_mug(mug_environment,mug_observation,mug_planner,stack)
        else:
            if not isinstance(frame,dict) or not callable(send) or not callable(grab):return reject('missing input or callback')
            if label=='board':
                if not callable(getattr(send,'target',None)):return reject('needs Cartesian and raw sinks')
                fc=_load(GROUP.parent,'fixed543')
                if fc.route(text)!=label:raise ValueError('route mismatch')
                result=fc.run(text,frame,send,grab,budget)
            else:
                if label=='shelf' and 'table_z'not in frame:return reject('needs observed countertop height')
                if label=='drawer' and any(n=='drawer42' or n.startswith('drawer42.')for n in sys.modules):
                    raise RuntimeError('fresh drawer worker required')
                for f in PILOT.glob('*.py'):
                    m=sys.modules.get(f.stem)
                    if m is not None and Path(m.__file__).resolve()!=f:raise RuntimeError('non-isolated worker')
                op=_load(PILOT,'policy')
                if op.select(text)!=label:raise ValueError('route mismatch')
                result=op.run(text,frame,send,grab,budget)
        return {'routed_skill':label,'controller_output':result}



def _base(text):
    if type(text) is not str:
        return None
    s = ' '.join(text.casefold().strip(' .!').split())
    if re.fullmatch('close (the )?(refrigerator|fridge)( doors?)?', s):
        return 'refrigerator'
    if re.fullmatch('pick the (wine|bottle) from the counter and place it in the cabinet', s):
        return 'shelf'
    s = s.replace('manuever', 'maneuver')
    return {'open the cabinet door': 'cabinet', 'turn on the sink and maneuver the spout to wash all locations of the sink basin': 'rinse', 'fully slide the top dishwasher rack in': 'rack', 'fully slide the top dishwasher rack out': 'rack', 'close the toaster oven door': 'oven', 'press the start button on the microwave': 'microwave', 'turn on the sink faucet': 'faucet', 'open the cabinet doors': 'cabinet', 'open the stand mixer head': 'mixer'}.get(s)

def _pair(text):
    if not isinstance(text, str) or len(text) > 180:
        return
    if re.fullmatch('turn off the (front|back) (left|right) burner of the stove', text.strip(' .').lower()):
        return 'stove'
    if re.fullmatch('open the (left|right|middle|center) drawer', ' '.join(text.lower().strip(' .').split())):
        return 'drawer'

MUG = 'pick the mug from the counter and place it under the coffee machine dispenser'

BOARD = 'pick up the sponge from the counter and clean the cutting board by briefly scrubbing or pressing down on the cutting board. once finished, release the sponge'

def _supplement(text):
    if not isinstance(text, str):
        return None
    sentence = ' '.join(text.casefold().split()).removesuffix('.')
    return {MUG: 'mug', BOARD: 'board'}.get(sentence)
