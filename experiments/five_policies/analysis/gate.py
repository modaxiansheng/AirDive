"""python3 gate.py TRIAL_LIST TRIAL_DATA OUT.json : the gate of the specification. Exit code 0: go on, 3: stop, 1: the trial is not complete.
A policy meets it when it solves between 20 % and 85 % of the 48 trial starts without a step AND at least one step rescues at least 5 starts (failure without, success with). At least 3 of the 5 policies must meet it."""
import json,sys
from pathlib import Path
import analysis as A,make_list as M
LOW,HIGH,RESCUES,NEEDED=.20,.85,5,3
def gate(R,L):
    out={}
    for p in M.POLICIES:
        y={b:{(r['suite'],r['variant_id']):R[r['eid']] for r in L if r['policy']==p and r['branch']==b} for b in M.BRANCHES};n=len(y['none']);assert all(set(v)==set(y['none']) for v in y.values());s=sum(x['success'] for x in y['none'].values())
        z=dict(starts=n,no_step=s,no_step_share=s/n,in_range=LOW*n<=s<=HIGH*n)
        for b in A.STEPS:d=[y[b][k]['success']-y['none'][k]['success'] for k in y[b]];z[b]=dict(solved=sum(x['success'] for x in y[b].values()),rescued=d.count(1),broken=d.count(-1))
        z['rescues_enough']=any(z[b]['rescued']>=RESCUES for b in A.STEPS);z['meets']=z['in_range'] and z['rescues_enough'];t=[x['seconds'] for v in y.values() for x in v.values() if x['seconds'] is not None];z['mean_seconds']=sum(t)/len(t) if t else None;out[p]=z
    met=[p for p in out if out[p]['meets']];return dict(go=len(met)>=NEEDED,met=met,needed=NEEDED,policies=out)
if __name__=='__main__':
    R,L,lost=A.load(sys.argv[1],sys.argv[2],'trial');r=dict(**gate(R,L),lost=lost);Path(sys.argv[3]).write_text(json.dumps(r,indent=1)+'\n')
    for p,z in r['policies'].items():print(f"{p:14} no step {z['no_step']}/{z['starts']} ({100*z['no_step_share']:.0f} %)",*[f"{b} {z[b]['solved']} (+{z[b]['rescued']} -{z[b]['broken']})" for b in A.STEPS],'meets' if z['meets'] else 'does not meet',sep='  ')
    print('GO' if r['go'] else 'STOP',f"{len(r['met'])} of {len(r['policies'])} policies meet the gate, {NEEDED} needed; episodes without a result: {len(lost)}");sys.exit(0 if r['go'] else 3)
