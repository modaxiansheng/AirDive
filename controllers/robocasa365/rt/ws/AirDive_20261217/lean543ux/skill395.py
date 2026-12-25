"""One serial Target50 controller. Import before other kitchen stacks in an isolated interpreter."""
from pathlib import Path
from hashlib import sha256
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BUNDLE = HERE.parent / 'pairs194'
sys.path[:0] = [str(BUNDLE), str(BUNDLE/'src')]
import flat_column181 as drawer
from scripts import kitchen_target as generic
from selection import side_for
from airdive_casa import adapter
BASE = '87ddb00e550b15b2348536219e05f070fbe2297a406b7d3933aafbb041731c4e'
SKILL = '5853f0373b41b586d9e947380601df59060eb7c3cfef4a8672f9f2c5829947eb'
if (generic is not drawer.kitchen_target or generic.fingerprint()!=BASE or drawer.fingerprint()!=SKILL
        or Path(adapter.__file__).resolve()!=BUNDLE/'src/airdive_casa/adapter.py'):
    raise RuntimeError('unexpected Target50 or drawer stack')
ORIGINAL = generic.rollout
def fingerprint():
    return sha256(bytes.fromhex(BASE+SKILL)+Path(__file__).read_bytes()).hexdigest()

def route(text):
    # Full imperative match only. Compound requests stay with their original handler.
    if drawer.eligible(text):
        return 'primary_drawer'
    return generic.route(text)

def rollout(env, obs, planner, mode, max_plans):
    if route(obs.instruction) != 'primary_drawer':
        return ORIGINAL(env, obs, planner, mode, max_plans)
    # Use proposal as spatial evidence. Never dispatch the downward press primitive.
    # A refusal must not fall through to a second, generic plan.
    record = drawer.rollout(env, obs, planner, mode, max_plans, enabled=True)
    if record.get('route')!='primary_drawer' or len(record['plans'])!=1:
        raise RuntimeError('unexpected control path')
    p=record['plans'][0]
    record['review395'] = dict(side=side_for(obs.instruction), proposed=p.get('action'),
        phases=[m['phase'] for m in record['moves']], failure=record.get('failure'))
    return record

def install_in_serial_worker():
    """Call in the existing isolated CPU evaluation context, after applying its resource checks."""
    with patch.object(generic, 'rollout', rollout), patch.object(generic, 'fingerprint', fingerprint):
        generic.main()
