"""One-shot ordering of unscored slots after a verified pre-observation reset failure.
The caller owns the batch lock, per-batch retry budget, and all receipt checks.
No access to action quality, controller choices or other batches.
"""
import gzip,json,os,re
from pathlib import Path
FAILURE='utils.cluttered_generator.UnStableError'
MESSAGE='All scene Unstable Error!'
def distinguish(exc, diag):
    kind=type(exc).__module__+'.'+type(exc).__name__
    if kind==FAILURE and str(exc)==MESSAGE:
        diag['reset_fault']=dict(stage='env.reset',kind=kind,message=MESSAGE)

def finalize(exc, diag):
    # Preserve a secondary teardown failure and never use it for reordering.
    original=diag.pop('_pending_reset_exception',None)
    if original is exc:distinguish(exc,diag)

def check(ok):
    if not ok:raise ValueError('inconsistent batch retry evidence')

def interrupted(row,spec,slot,lease):
    if 'reset_fault' not in row:return False
    check(type(row.get('batch')) is int and type(row.get('slot')) is int)
    check((row['batch'],row['slot'],row['lease_sha256'])==(spec['batch'],slot,lease))
    item=spec['jobs'][slot]
    check(row['uid']==item['uid'] and json.dumps(row['job'],sort_keys=True)==json.dumps(item['job'],sort_keys=True))
    check(row['reset_fault']==dict(stage='env.reset',kind=FAILURE,message=MESSAGE))
    check(not any(k in row for k in ('reset_s','head_rgb_sha256','success','status','native','motion_ms')))
    check(re.fullmatch('[0-9]{5}',row['worker']) and row['traceback'].rstrip().endswith(FAILURE+': '+MESSAGE))
    return type(row.get('steps_seen')) is int and row['steps_seen']==0

def ordered(missing, outstanding):
    check(len(missing)==len({i for i,_ in missing}) and set(outstanding)<={i for i,_ in missing})
    return sorted(missing,key=lambda x:x[0] in outstanding)

def order_retries(root,spec,missing,lease):
    if spec['batch']>=1260 or len(missing)<2:return missing
    prefix='%04d.'%spec['batch']
    attempts=[(root/'attempts'/(prefix+str(k))) for k in range(1,4)]
    # A first attempt, incomplete worker cleanup or a mismatched retry must
    # never change the order of an untouched batch.
    if not os.path.lexists(attempts[0]):return missing
    by_worker=set()
    for k,p in enumerate(attempts):
        if not os.path.lexists(p):continue
        check(k<2 and p.is_file()and not p.is_symlink()and p.stat().st_size<8192)
        proof=json.loads(p.read_bytes())
        check(proof['batch']==prefix[:-1]and type(proof['rc'])is int and proof['rc']not in (0,2,75))
        check(re.fullmatch('[0-9]{5}',proof['worker']))
        by_worker.add(proof['worker'])
    delayed=set()
    for i,dest in missing:
        uid=spec['jobs'][i]['uid']
        check(re.fullmatch('[a-f0-9]{16}',uid) and dest==root/'results'/(uid+'.json.gz'))
        check(not os.path.lexists(dest))
        for f in (root/'errors').glob(uid+'-*.json.gz'):
            check(re.fullmatch(uid+r'-[0-9]+\.json\.gz',f.name) and f.is_file() and not f.is_symlink())
            with gzip.open(f,'rb')as z:raw=z.read((4<<20)+1)
            check(len(raw)<=4<<20)
            row=json.loads(raw)
            if interrupted(row,spec,i,lease) and row['worker']in by_worker:delayed.add(i)
    return ordered(missing,delayed)
