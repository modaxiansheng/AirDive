"""python episode.py --phase P --policy NAME --sock S --card N --stop FILE --live FILE --owner PID [--start NAME] : one worker = one process, one simulator at a time, one policy server.
Takes episodes of its policy from the list until none is left, a stop file is there or its owner (the queue) is gone; it stops only between episodes.
Exit code 0: nothing left or asked to stop; 3: the policy server or the card is lost; 4: three program faults in a row.
Its log never shows an outcome."""
import argparse,hashlib,json,os,sys,time,traceback
from pathlib import Path
import numpy as np
import common,proto
ap=argparse.ArgumentParser()
for k in ('phase','policy','sock','stop','live'):ap.add_argument('--'+k,required=True)
for k in ('card','owner'):ap.add_argument('--'+k,type=int,default=0)
ap.add_argument('--start',default='')              # only the start with this name, such as s0r-v275 (all three branches)
class Lost(Exception):pass
def ask(C,m):
    try:return C.ask(m,timeout=300)
    except (OSError,EOFError,TimeoutError) as e:raise Lost('policy server: '+repr(e)) from e
    except RuntimeError as e:
        if 'CUDA' in repr(e):raise Lost(repr(e)) from e
        raise                                                     # the server lives and refuses this request: a program fault

def partner(r):return r['eid'].replace('-restart-','-none-')
def prefix(r,D):
    """What the start's own run without a step did before the restart time: commands, times of the policy calls and the row. None if that run has no result."""
    a=json.loads((D/'out'/f'{partner(r)}.json').read_text())
    if a.get('dropped'):return None
    assert (a['policy'],a['branch'],a['variant'],a['env_seed'],a['policy_seed'],a['limit'])==(r['policy'],'none',r['variant'],r['env_seed'],r['policy_seed'],r['limit'])
    with np.load(D/'trace'/a['trace_file']) as z:T,calls,waits=z['trace'],z['calls'],z['waits']
    at=int(r['restart_at']);assert len(T)==a['steps'];return a,T[:at],calls[calls<at],waits[calls<at]

def episode(r,k,C,D,beat):
    """One episode of the list. Policy, simulator and steps are used as they are; every command goes through World.step.
    restart: the commands of the start's own run without a step are replayed up to the restart time, so that both branches are the same run until then
    (the card's pictures are not exactly repeatable; the policy would drift apart). If the run without a step has no result, the policy itself runs from the start."""
    import steps
    from world import World
    eid,limit,branch,seed=r['eid'],int(r['limit']),r['branch'],int(r['policy_seed']);t0=time.time();w=World(r['suite'],r['variant'],int(r['env_seed']),limit)
    try:
        t1=time.time();assert w.instruction==r['instruction'],'command';name,true=w.truth();joints=w.home_joints;look=restart=None;call=0;policy_s=wait_s=0.;plan=[];mode=None;seen=[];waits=[];life=0;before=0.;replay=None
        def save(top):
            import cv2;cv2.imwrite(str(D/'shot'/f'{eid}.{k}.jpg'),top.camera.rgb[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
        if branch=='look':look=steps.look(w,save)
        at=int(r['restart_at']) if branch=='restart' else None
        old=prefix(r,D) if branch=='restart' else None
        if old:
            a,T0,c0,s0=old;assert (w.state_hash,w.scene_hash)==(a['state_hash'],a['scene_hash']),'the start differs from the run without a step'
            for x in T0:
                w.step(x[:7],'absolute' if x[7] else 'delta')
                if w.steps%50==0:beat()
            N=np.asarray(w.trace);off=float(np.abs(N[:,8:17]-T0[:,8:17]).max());assert off<1e-6 and (N[:,17]==T0[:,17]).all(),('the replay differs',off)
            replay=dict(of=a['eid'],trace_file=a['trace_file'],steps=len(T0),max_difference=off);call=len(c0);seen=[int(x) for x in c0];waits=[float(x) for x in s0];before=float(s0.sum());mode=a['mode']
        while not w.done:
            if w.steps==at and restart is None:                   # commands planned before the restart are thrown away
                beat();restart=steps.restart(w);plan=[];life=1;continue
            if not plan:
                # After a restart the policy gets a new episode name (it forgets everything) and goes on with fresh random numbers (the call number goes on).
                beat();t=time.time();a=ask(C,dict(op='act',episode=f'{eid}.{k}.{life}',seed=seed,call=call,instruction=r['instruction'],**w.obs()));waits.append(time.time()-t);wait_s+=waits[-1];policy_s+=a['seconds']
                seen.append(w.steps);plan,mode=list(a['actions']),a['mode'];call+=1
            w.step(plan.pop(0),mode)
        run=time.time()-t1+before;T=np.asarray(w.trace);cost=(look or restart or dict(steps=0))['steps'];found=look is not None and look['found']
        assert len(T)==w.steps<=limit and np.isfinite(T).all() and bool(T[-1,-1])==w.success and not T[:-1,-1].any() and (w.success_step==w.steps if w.success else w.steps==limit)
        np.savez_compressed(D/'trace'/f'{eid}.{k}.npz',trace=T,calls=np.asarray(seen,dtype=int),waits=np.asarray(waits,dtype=float))
        return dict(success=int(w.success),success_step=w.success_step,steps=w.steps,step_cost=cost,seconds=round(run,2),step_ran=int(look is not None or restart is not None),
            look_found=int(found) if look else None,target_x=look['target'][0] if found else None,target_y=look['target'][1] if found else None,true_x=float(true[0]),true_y=float(true[1]),true_z=float(true[2]),true_name=name,
            look=look,restart=restart,replay=replay,replayed_wait_s=round(before,2),calls=call,mode=mode,open_s=round(t1-t0,2),policy_s=round(policy_s,2),wait_s=round(wait_s,2),bddl_text=w.bddl_text,state_hash=w.state_hash,scene_hash=w.scene_hash,image_hash=w.image_hash,
            commands=hashlib.sha256(T[:,:8].tobytes()).hexdigest(),start_joints=np.round(joints,5).tolist(),renderer=w.renderer,trace_file=f'{eid}.{k}.npz')
    finally:w.close()

def main():
    A=ap.parse_args();D,seal=common.folder(A.phase);Q=common.Claims(D);R=[r for r in common.rows(A.phase) if r['policy']==A.policy and A.start in ('',r['eid'].split('-',1)[1].rsplit('-',2)[0])];assert R
    owner=common.born(A.owner) if A.owner else None;C=proto.Client(A.sock,wait_s=60);I=ask(C,{'op':'info'});assert I['policy']==A.policy,I['policy']
    if seal:assert I['weights_sha']==seal['weights'][A.policy],'the weights are not the sealed ones'
    info=dict(code=common.code(),list=common.digest(common.LIST[A.phase]),weights_sha=I['weights_sha'],versions=I['versions'],gpu=I['gpu'],host=common.HOST,card=A.card);say=lambda *a:print(time.strftime('%F %T'),*a,flush=True);say('ready',A.policy,len(R),'episodes in the list')
    live=Path(A.live);stops=[Path(A.stop),common.H/'control/STOP',common.H/'control/YIELD'];bad=0
    asked=lambda:any(x.exists() for x in stops) or (A.owner and common.born(A.owner)!=owner)
    while True:
        n=late=0                                                  # further rounds pick up faults, cut attempts and restarts whose run without a step was not finished
        for r in R:
            if asked():return say('asked to stop') or 0
            if r['branch']=='restart' and not Q.out(r['eid']).exists() and not Q.out(partner(r)).exists():late+=1;continue
            with common.room() as fits:k=Q.take(r) if fits else None
            if not fits:return say('the limit of episodes is reached') or 0
            if k is None:continue
            n+=1;live.write_text(json.dumps([r['eid'],k]));beat=lambda:os.utime(live)
            try:rec=episode(r,k,C,D,beat)
            except Lost as e:Q.end(r['eid'],k,'cut',e);say('LOST',r['eid'],e);return 3
            except Exception:
                t=traceback.format_exc();Q.end(r['eid'],k,'fault',t);say('FAULT',r['eid'],t[-1500:]);bad+=1
                if bad>=3:return 4
                continue
            bad=0;common.put(Q.out(r['eid']),{**r,**rec,**info,'attempt':k,'time':time.strftime('%F %T%z')});say('done',r['eid'],'attempt',k)
        if not n and not late:return say('nothing left') or 0
        if not n:os.utime(live);time.sleep(5)                     # the missing runs are being made by other workers
if __name__=='__main__':sys.exit(main())
