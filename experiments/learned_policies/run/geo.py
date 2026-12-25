"""python geo.py LIST DATA POLICY [PART/PARTS] [STOPFILE] : unchanged code of xfer/. Branches of xfer/skill.py:
Geometry (direct tracking): initial K, look W. GeometryFB (class Corrected, feedback correction after lower and place): initial U, look X."""
import os,sys,traceback,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));import common
ARM=dict(Geometry=dict(initial='K',look='W'),GeometryFB=dict(initial='U',look='X'));policy=sys.argv[3];part,parts=map(int,sys.argv[4].split('/')) if len(sys.argv)>4 else (0,1);stop=sys.argv[5] if len(sys.argv)>5 else ''
data=common.Data(sys.argv[2],sys.argv[1]);G=data.root/'geo';os.environ['XFER_DATA']=str(G)
for d in 'inputs score vision out claims drop'.split():(G/d).mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(common.RUN.parent/'xfer'))
import sim
_enter=sim.Scene.__enter__
def enter(self):
    s=_enter(self);global SCENE;SCENE=common.scene(s.n.sim.model);return s
sim.Scene.__enter__=enter      # only reads
R=[r for r in common.rows(sys.argv[1]) if r['policy']==policy];R=[r for i,r in enumerate(R) if i//2%parts==part];bad=0      # both branches of a start stay in one job
for turn in range(2):
    for r in R:
        if stop and os.path.exists(stop):print('asked to stop between episodes',flush=True);sys.exit(0)
        k=data.claim(r['eid'])
        if k is None:continue
        case=dict(start=r['eid'],suite=r['suite'],variant='pro',task=r['task'],episode=r['start'],init='official',limit=r['limit'],light=0,seed=r['env_seed']);arm=ARM[policy][r['branch']]
        try:e=sim.execute(case,arm,r['eid'],None)
        except Exception:
            data.fail(r['eid'],k,traceback.format_exc()[-3000:]);print('FAULT',r['eid'],traceback.format_exc()[-600:],flush=True);bad+=1
            if bad>=3:sys.exit('three faults in a row: this worker stops before it uses up more attempts')
            continue
        bad=0
        data.done(r['eid'],{**r,**{x:e[x] for x in ('success','steps','failure','error','moves','plan','state','command','trajectory','image','branch_image','reset_s','policy_s','renderer','host')},'arm':arm,'scene':SCENE,'xfer_code':e['code'],'machine':os.environ['MACHINE'],'code':common.CODE,'attempt':k,'time':time.strftime('%F %T%z')})
        print(time.strftime('%T'),r['eid'],'success',e['success'],'steps',e['steps'],e['failure'],e['error'],flush=True)
