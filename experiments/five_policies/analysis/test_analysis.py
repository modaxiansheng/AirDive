"""Made-up outcomes with known answers through the real files. No real result is read."""
import csv,json,subprocess,sys
from itertools import combinations
from pathlib import Path
import numpy as np,pytest
import analysis as A,gate,make_list as M
H=Path(__file__).parent;LISTS=H/'lists';BUILT={k:A.frozen(k) for k in ("counted", "trial", "rerun", "development")};near=lambda a,b:abs(a-b)<1e-9;GI={g:i for i,g in enumerate(A.G)}
for items in BUILT.values():
    for item in items:
        for key in ("task", "variant_id", "rep", "policy_seed", "limit", "usual_limit", "restart_at", "env_seed", "in_trial"):
            if key in item:
                item[key] = int(item[key])
def rows(f,which='counted'):
    """f(policy index, group index, half, number of the start inside group and half, branch) -> success step (0: failure)."""
    seen={};out=[]
    for r in BUILT[which]:
        k=(r['policy'],r['group'],r['half']);v=seen.setdefault(k,[]);v.append(r['variant_id']) if r['variant_id'] not in v else None
        s=int(f(A.P.index(r['policy']),GI[r['group']],r['half'],v.index(r['variant_id']),r['branch']));c=0 if r['branch']=='none' or (r['branch']=='restart' and 0<s<=r['restart_at']) else 40
        x=dict(r,success=int(s>0),success_step=s or None,steps=s or r['limit'],step_cost=c if not s else min(c,s),seconds=10.)
        if r['branch']=='look':x.update(look_found=1,target_x=.1,target_y=.2,true_x=.1,true_y=.21)
        out.append(x)
    return out
def run(R,tmp,*more):
    (tmp/'d.jsonl').write_text('\n'.join(map(json.dumps,R)));r=A.main([str(LISTS/'counted.csv'),str(tmp/'d.jsonl'),str(tmp/'out'),*more]);assert r['verdict']['claim'] in (tmp/'out/table.md').read_text() and len(M.read(tmp/'out/rows.csv'))==10800;return json.loads((tmp/'out/result.json').read_text())
gain=lambda own,step='look':lambda p,g,h,i,b:100 if g not in own[p] or b==step else 0
# ---- exact small cases by hand
def test_schedule_by_hand():
    assert A.schedule([3,1,0,-2],2).tolist()==[1,1,0,0] and A.schedule([3,0,0,-2],2).tolist()==[1,0,0,0]          # places stay empty
    assert np.allclose(A.schedule([5,2,2,2,1],2),[1,1/3,1/3,1/3,0]) and np.allclose(A.schedule([4,4,4,4],3),.75)
    assert A.schedule([2,2,1,0],None).tolist()==[1,1,1,0] and A.schedule([-1,-1],1).tolist()==[0,0];assert A.ties([5,2,2,2,1],2)==dict(places_used=2.,places_decided_by_ties=1,tied_groups=[1,2,3])
    assert np.allclose(A.schedule([[5,2,2,2,1],[0,0,1,0,0]],2),[[1,1/3,1/3,1/3,0],[0,0,1,0,0]])
def test_V_and_L_by_hand():
    g=np.array([[.5,0,0,-.5],[0,1,0,0]]);S=np.array([[1,0,0,0],[0,1,0,0.]]);assert A.V_terms(g,S,.25).sum(1).tolist()==[.5,.75]          # .5-.25*0 ; 1-.25*1
    assert A.pairs(2)==[(0,1),(1,0)] and A.L_terms(g,S).sum(1).tolist()==[1.,.5]                                       # target 1 with the schedule of 0 loses 1, target 0 loses .5
def test_predicted_and_ties_by_search():
    rng=np.random.default_rng(3)
    for _ in range(300):
        a,b=rng.integers(-2,4,(2,7));Q=[list(q) for n in range(4) for q in combinations(range(7),n)];s=[a[q].sum() for q in Q];u=[b[q].sum() for q in Q];assert A.predicted(a,b,3)==max(u)-min(y for x,y in zip(s,u) if x==max(s))
    for _ in range(30):
        nets=rng.integers(0,3,(5,40));g=rng.normal(size=(5,40));t=A.tie_range(g,nets)
        for _ in range(30):
            S=np.zeros((5,40))
            for p in range(5):o=np.lexsort((rng.random(40),-nets[p]))[:10];S[p,o]=nets[p][o]>0
            for q,x in (('V',A.V_terms(g,S)),('L',A.L_terms(g,S))):assert t[q]['worst']-1e-9<=100*x.mean()<=t[q]['best']+1e-9
def test_interval():
    assert len(np.unique(A.TASK))==20 and all((A.TASK==t).sum()==2 for t in range(20)) and (A.ALL[:,0::2]==A.ALL[:,1::2]).all() and (A.ALL.sum(1)==40).all() and len(A.ALL)==10000
    x=np.repeat(np.arange(20)/20,2);rng=np.random.default_rng(0);c=A.ci(x);b=np.sort([100*x[::2][rng.integers(0,20,20)].mean() for _ in range(20000)]);assert near(c['estimate'],47.5) and abs(c['low']-b[500])<.5 and abs(c['high975']-b[-250])<.6 and c['low975']<c['low']
    assert near(A.ci(x,keep=A.ROBOT)['estimate'],47.5) and A.ci(np.r_[np.ones(20),np.zeros(20)],keep=A.TASK<10)['low']==100
def test_verdict():
    t=lambda a,b,c=None:dict(low=a,high=b,low975=a if c is None else c);D=lambda V,L:A.verdict(V,L)
    assert [D(t(1,2),x)['row'] for x in (t(1,3),t(-1,1.9),t(-1,2),t(0,1))]==['holds','schedules transfer','undecided','schedules transfer'] and D(t(0,2),t(1,3))['row']=='no value' and D(t(1,2),t(.1,1.5))['loss_below_2']
    h,weak,no,un=D(t(1,2),t(1,3)),D(t(1,2),t(1,3,-.1)),D(t(-1,2),t(1,3)),D(t(1,2),t(-1,3))
    assert A.overall(dict(look=weak,restart=weak))['claim']=='holds for both steps' and A.overall(dict(look=h,restart=no))['claim']=='holds for look only';z=A.overall(dict(look=un,restart=weak));assert z['claim']=='holds for no step' and z['per_step']['restart']=='undecided' and z['note']
# ---- whole study
def test_known_differences(tmp_path):
    own=[range(8*p,8*p+8) for p in range(5)];r=run(rows(lambda p,g,h,i,b:100 if g not in own[p] or b!='none' else 0),tmp_path)          # 8 groups of its own each, always rescued
    for s in A.STEPS:
        m=r['steps'][s]['main'];assert near(m['V']['estimate'],100*8*.75/40) and near(m['L']['estimate'],20) and all(near(c['estimate'],20) for c in m['L_by_pair'].values()) and m['verdict']['row']=='holds'
    d=r['steps']['look'];assert r['verdict']['claim']=='holds for both steps' and near(d['same policy, calibration resampled']['loss_mean'],0) and d['same policy, calibration resampled']['share_of_draws_at_least_L']==0 and d['L_pairs']['without the pair of the last study']['pairs']==18==d['L_pairs']['different makers of the weights']['pairs'] and d['L_pairs']['different makers and different kinds of model']['pairs']==16
    b=d['budgets'];assert near(b['5']['V']['estimate'],100*8*(5/8-5/40)/40) and near(b['5']['L']['estimate'],12.5) and near(b['no cap']['L']['estimate'],20) and near(b['no cap']['V']['estimate'],100*8*.8/40)
    c=d['one common schedule'];assert near(c['V']['estimate'],0) and near(c['loss_against_own']['estimate'],15) and near(d['ranked by own failures']['loss_against_ranked_by_gain']['estimate'],0)
    q=d['predicted against held-out loss'];assert near(q['mean_worst_case_formula'],20) and near(q['mean_calibration_loss'],20) and q['rank_correlation_formula'] is None
    z=r['success']['X-VLA'];assert z['no_step']==320 and z['look']==dict(always=400,always_usual_limit=400,rescued=80,broken=0,own_schedule_per_100=100.);assert r['look target']['Pi0.5']['right']==720 and near(r['look target']['Pi0.5']['median_error_cm'],1) and r['cost']['Pi0.5']['look']['commands_of_the_step_where_it_ran']==40
def test_two_identical_policies_and_no_loss(tmp_path):
    own=[range(0,8),range(0,8),range(8,16),range(16,24),range(24,32)];r=run(rows(gain(own)),tmp_path);d=r['steps']['look']['main'];p=d['L_by_pair'];assert p['Pi0.5 -> OpenVLA-OFT-R']==p['OpenVLA-OFT-R -> Pi0.5']=={k:0. for k in ('estimate','low','high','low975','high975')} and near(p['Pi0.5 -> X-VLA']['estimate'],20)
    assert r['steps']['restart']['main']['verdict']['row']=='no value' and r['verdict']['claim']=='holds for look only'
    r=run(rows(gain([range(8)]*5)),tmp_path);assert r['steps']['look']['main']['L']['high']==0 and r['steps']['look']['main']['verdict']['row']=='schedules transfer' and r['verdict']['claim']=='holds for no step'
def test_identical_policies_with_noise():
    """Two policies with the same probabilities but their own draws: loss near 0 on average, and the resampled same-policy loss is not below it."""
    rng=np.random.default_rng(7);L=[];N=[]
    for _ in range(40):
        q=rng.beta(.5,.8,40)[None,:,None];a,b=(rng.random((5,40,n))<q for n in (8,10));r=A.analyse(a.astype(int),b.astype(int),np.zeros((5,40,8),int));L.append(r['main']['L']['estimate']);N.append(r['same policy, calibration resampled']['loss_mean'])
    assert abs(np.mean(L))<.3 and np.mean(N)>-.1,(np.mean(L),np.mean(N))
def test_tie_at_last_place(tmp_path):
    r=run(rows(gain([range(12)]*5)),tmp_path);d=r['steps']['look'];s=d['schedules']['SmolVLA'];assert len(s['given'])==12 and all(near(x,10/12) for x in s['given'].values()) and s['places_decided_by_ties']==10 and near(d['main']['V']['estimate'],100*12*(10/12-.25)/40) and near(d['ties, range']['L']['best'],0)
def test_other_category(tmp_path):
    # robot groups (even numbers) of tasks 0-4 gain for all, layout groups of tasks 5-9: the schedule of the other category is useless
    r=run(rows(gain([[0,2,4,6,8,11,13,15,17,19]]*5)),tmp_path);o=r['steps']['look']['other category'];assert near(o['both directions']['loss']['estimate'],25) and near(o['both directions']['V_of_other']['estimate'],-25*.25) and near(o['robot -> layout']['V_of_own']['estimate'],25*.75);assert near(r['steps']['look']['categories']['Objects Layout']['same_schedule']['V']['estimate'],25*.75)
def test_usual_limit(tmp_path):
    r=run(rows(lambda p,g,h,i,b:100 if g>=8 else 300*(b=='look')),tmp_path);d=r['steps']['look'];assert near(d['main']['V']['estimate'],15) and near(d['usual limits (220 and 280), schedules made again']['V']['estimate'],0) and r['success']['Pi0.5']['look']['always_usual_limit']==320
def test_lost_rows(tmp_path):
    R=rows(gain([range(8)]*5));x=next(r for r in R if r['half']=='heldout' and r['branch']=='look' and GI[r['group']]==20);x.update(success=None,success_step=None,steps=None,step_cost=None,seconds=None,dropped=1);r=run(R,tmp_path)
    assert r['lost']==[x['eid']] and x['eid'] in (tmp_path/'out/table.md').read_text() and r['success'][x['policy']]['look']['broken']==1 and r['steps']['look']['main']['V']['estimate']>15 and near(r['steps']['look']['sensitivity']['starts with a lost episode removed']['V']['estimate'],15)
def test_refusals(tmp_path):
    R=rows(gain([range(8)]*5))
    def no(S,word):
        with pytest.raises((SystemExit,AssertionError),match=word):run(S,tmp_path)
    no(R[:-1],'no row yet');no(R+[R[0]],'two rows');no([dict(R[0],eid='x')]+R[1:],'not in the list');no([dict(R[0],half='heldout')]+R[1:],'differs');no([dict(R[0],success=2)]+R[1:],'impossible');no([dict(R[0],success=1,success_step=None)]+R[1:],'impossible')
    no([{k:v for k,v in R[0].items() if k!='steps'}]+R[1:],'fields missing');no([{k:v for k,v in R[1].items() if k!='target_x'}]+R[:1]+R[2:],'fields missing');no([dict(R[0],code='a'),dict(R[1],code='b')]+R[2:],'code')
    (tmp_path/'l.csv').write_text('\n'.join((LISTS/'counted.csv').read_text().split('\n')[:-2])+'\n')
    with pytest.raises(ValueError,match="list is not"):A.load(tmp_path/'l.csv',tmp_path/'d.jsonl')
def test_formats(tmp_path):
    R=rows(gain([range(8)]*5));(tmp_path/'f').mkdir();[(tmp_path/'f'/f"{r['eid']}.json").write_text(json.dumps(r)) for r in R];k=list(dict.fromkeys(q for r in R for q in r))
    with open(tmp_path/'d.csv','w',newline='') as f:w=csv.DictWriter(f,k,restval='');w.writeheader();w.writerows(R)
    a,b=(A.study(*A.load(LISTS/'counted.csv',tmp_path/n)) for n in ('f','d.csv'));assert json.dumps(a)==json.dumps(b)
# ---- gate
def trial(f):
    R=rows(f,'trial');return {r['eid']:{**r,'lost':False} for r in R},BUILT['trial']
def test_gate(tmp_path):
    n={}
    def f(solved,saved):
        """solved[p] starts solved without a step, saved[p] more with restart; starts counted over the whole policy."""
        def g(p,gi,h,i,b):k=gi if i==0 else 40+sorted(EXTRA).index(gi);return 100 if k<solved[p] or (b=='restart' and k<solved[p]+saved[p]) else 0
        return trial(g)
    EXTRA=[GI[g] for g in {r['group'] for r in BUILT['development'] if r['in_trial']} if sum(r['group']==g and r['in_trial'] for r in BUILT['development'])==2];assert len(EXTRA)==8
    r=gate.gate(*f([10,40,20,9,41],[5,5,5,30,7]));assert r['go'] and r['met']==list(A.P[:3]) and r['policies']['Pi0.5']['no_step']==10 and r['policies']['Pi0.5']['restart']==dict(solved=15,rescued=5,broken=0)          # 9/48 and 41/48 are outside 20-85 %
    r=gate.gate(*f([10,40,20,9,41],[5,5,4,30,7]));assert not r['go'] and len(r['met'])==2
    R=list(f([10,40,20,9,41],[5,5,4,30,7])[0].values());(tmp_path/'t.jsonl').write_text('\n'.join(map(json.dumps,R)));c=lambda:subprocess.run([sys.executable,'-B','gate.py','lists/trial.csv',tmp_path/'t.jsonl',tmp_path/'g.json'],cwd=H,capture_output=True,text=True)
    q=c();assert q.returncode==3 and 'STOP' in q.stdout,q;(tmp_path/'t.jsonl').write_text('\n'.join(map(json.dumps,R[1:])));assert c().returncode==1
def test_rerun_and_gate_option(tmp_path):
    f=lambda p,g,h,i,b:100*(g%2) if b=='none' else 100;T=rows(f,'trial');Q=[dict(r,success=1-r['success'] if j<3 else r['success']) for j,r in enumerate(rows(f,'rerun')) if r['branch']!='restart'];(tmp_path/'t.jsonl').write_text('\n'.join(map(json.dumps,T)));(tmp_path/'q.jsonl').write_text('\n'.join(map(json.dumps,Q)))
    (tmp_path/'g.json').write_text(json.dumps(dict(policies={p:dict(meets=p!='SmolVLA') for p in A.P})));r=run(rows(f),tmp_path,'--trial',str(LISTS/'trial.csv'),str(tmp_path/'t.jsonl'),'--rerun',str(tmp_path/'q.jsonl'),'--gate',str(tmp_path/'g.json'))
    assert r['rerun']['Pi0.5, none']==dict(starts=40,changed=3) and len(r['rerun'])==10 and 'only the 4 policies that met the gate' in r['steps']['look']['sensitivity']
def test_last_study():
    import compare_last;compare_last.main()
