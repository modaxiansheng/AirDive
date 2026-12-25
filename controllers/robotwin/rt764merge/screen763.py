"""Fresh starts: try the listed seeds of one task in order and keep the first that RoboTwin's own check accepts.

The check is the official one, through the unchanged adapter with expert_check=true: the scene must be stable, and the official
expert must solve it once. The sentence is then drawn by the official generator for that seed, from the unseen split.
No policy runs here. Task, seed and sentence are all that leaves this process; the trial later sets the scene up again
from the seed and passes the sentence, exactly like the 250 rows."""
import json,os,sys,time,traceback
from pathlib import Path
def write(p,x):t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=1));os.replace(t,p)
def main(spec,out):
    from airdive.adapters import robotwin
    import fixes763,entry676
    s=json.loads(Path(spec).read_bytes());out=Path(out);out.mkdir();tried=[];found=None
    begin=time.time()
    for seed in s['seeds']:
        if time.time()-begin>1200:break                  # the scheduler ends the process after 1800 s
        t=time.time();row=dict(seed=seed);tried.append(row)
        env=robotwin.make(suite='robotwin',task=s['task'],seed=seed,episode=0,config='demo_randomized',expert_check=True)
        try:
            text=env.reset().instruction
            if env.language_source!='unseen'or not text.strip():raise RuntimeError('language source '+str(env.language_source))
            row['kind']='accepted'
            found=dict(config='demo_randomized',episode=0,expert_check=False,instruction=text,seed=seed,suite='robotwin',task=s['task'])
        except Exception as e:
            w=traceback.format_exc();row.update(kind='unstable'if'UnStableError'in w else'expert'if'during expert screening'in w else'error',why=w[-600:])
        finally:env.close()
        row['seconds']=round(time.time()-t,1);write(out/'progress.json',tried)
        if found:break
    if not found and all(r['kind']=='error'for r in tried):raise RuntimeError('every seed ended in an error of the installation: '+tried[-1]['why'])
    x=dict(job=found,tried=tried)
    if found:
        fixes763.build(entry676);x['old']=fixes763.label(found['instruction'],old=True);x['new']=fixes763.label(found['instruction'])
    write(out/'screen.json',x);print('SCREENED',s['task'],found and found['seed'],flush=True)
