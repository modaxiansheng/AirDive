"""python3 compare_last.py : runs the formulas of analysis.py on the public table of the last study (27 tasks, 3 policies, 7 places, 12 + 18 starts) and compares them with the earlier code and with its own analysis.py on random inputs. Nothing of the last study is written to."""
import csv,gzip,importlib.util,sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
import analysis as A
OLD=Path(__file__).resolve().parents[2]/"learned_policies"
TABLE=OLD/"episodes.csv.gz"
POL=('Geometry','Pi0.5','OpenVLA-OFT')
def table(path=TABLE):
    """Look minus no look, policies x tasks (order of the last study) x starts."""
    R=[r for r in csv.DictReader(gzip.open(path,'rt')) if r['purpose']=='main'];Y={(r['policy'],r['suite'],int(r['task']),r['half'],int(r['start']),r['branch']):int(r['success']) for r in R}
    T=list(dict.fromkeys((r['suite'],int(r['task'])) for r in R));T=sorted(T,key=lambda t:(['libero_spatial_swap','libero_spatial_task','libero_object_swap','libero_object_task'].index(t[0]),t[1]))
    return T,{h:np.array([[[[Y[p,*t,h,s,b] for b in ('initial','look')] for s in sorted({k[4] for k in Y if k[1:4]==(*t,h)})] for t in T] for p in POL]) for h in ('calibration','heldout')}
def old():
    """The analysis module of the last study, loaded beside ours."""
    keep=sys.modules.pop('make_list');sys.path.insert(0,str(OLD/'run'))
    try:s=importlib.util.spec_from_file_location('old_analysis',OLD/'run/analysis.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
    finally:sys.path.pop(0);sys.modules['make_list']=keep
def main():
    T,Y=table();inc={h:Y[h][...,1]-Y[h][...,0] for h in Y};k,n=7,27;W=A.draws(np.arange(n),seed=20261227);net=inc['calibration'].sum(2);g=inc['heldout'].mean(2);S=A.schedule(net,k);v,l=A.V_terms(g,S,k/n),A.L_terms(g,S);PP=A.pairs(3)
    mine=dict(V=A.ci(v.mean(0),W),L=A.ci(l.mean(0),W),vla=A.ci(l[[i for i,q in enumerate(PP) if 0 not in q]].mean(0),W))
    O=old()
    ours = np.array([O.schedule(x)[0] for x in net])
    old_v, old_l = O.terms(g,ours)
    ref = dict(V=O.ci(old_v.mean(1)),L=O.ci(old_l.mean(1)),vla=O.ci(old_l[:,[i for i,q in enumerate(PP) if 0 not in q]].mean(1)))
    for q in mine:
        assert all(abs(mine[q][x]-ref[q][x])<1e-9 for x in ("estimate","low","high"))
    assert (f"{mine['V']['estimate']:.2f}",f"{mine['vla']['estimate']:.2f}")==("11.90","13.89")
    for i,p in enumerate(POL):
        assert abs(A.ci(v[i],W)['low']-O.ci(old_v[:,i])['low'])<1e-9
    for i,(a,b) in enumerate(PP):
        assert abs(A.ci(l[i],W)['high']-O.ci(old_l[:,i])['high'])<1e-9
    rng=np.random.default_rng(1)
    for _ in range(3000):
        nets=rng.integers(-3,rng.integers(1,9),(3,27));gg=rng.normal(size=(3,27));SS=A.schedule(nets,7);SI=[O.schedule(x) for x in nets];assert np.allclose(SS,[s for s,_ in SI],atol=1e-12)
        vo,lo=O.terms(gg,SS);assert np.allclose(vo.T,A.V_terms(gg,SS,7/27)) and np.allclose(lo.T,A.L_terms(gg,SS));a,b=O.tie_range(gg,nets,[i for _,i in SI]),A.tie_range(gg,nets,7);assert all(abs(a[q][x]-b[q][x])<1e-9 for q in a for x in a[q]);assert O.predicted(nets[0],nets[1],7)==A.predicted(nets[0],nets[1],7)
        assert O.spearman(nets[0],nets[1]) is None or abs(O.spearman(nets[0],nets[1])-A.spearman(nets[0],nets[1]))<1e-12
    print('schedule, V, L, tie range, paper formula and rank correlation equal to the last analysis.py on 3,000 random inputs')
if __name__=='__main__':main()
