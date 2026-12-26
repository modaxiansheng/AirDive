"""python3 analysis.py LIST DATA OUT [--trial TRIAL_LIST TRIAL_DATA --rerun RERUN_DATA] [--gate GATE_JSON] : the analysis of RULES.md. Writes OUT/result.json, table.md, rows.csv.
DATA: a folder of one JSON file per episode, a .jsonl, or a .csv(.gz); one row per episode of LIST with the fields NEED (others are kept). Every episode of the list needs a row: without one, nothing is computed. A row with dropped=1 or an empty success is an episode without a result: it counts as a failure and is listed.
No option changes a criterion. Units: successes per 100 requests. g(b,t) = step minus no step on the 10 held-out starts of group t; S(b,t) = share of the budget for group t from the 8 calibration starts only."""
import argparse,csv,gzip,hashlib,json,sys
from collections import Counter
from itertools import permutations
from pathlib import Path
import numpy as np
import make_list as M
P=tuple(M.POLICIES);STEPS=('look','restart');G=[M.gname(g) for g in M.GROUPS];SLOTS=10;SHARE=SLOTS/len(G);N=10000;SEED=20261229;NULL=2000;WRONG=.03
MAKER={'Pi0.5':'RLinf','OpenVLA-OFT-R':'RLinf','OpenVLA-OFT-S':'moojink','X-VLA':'2toINF','SmolVLA':'LeRobot'};KIND={'Pi0.5':'pi0.5','OpenVLA-OFT-R':'openvla-oft','OpenVLA-OFT-S':'openvla-oft','X-VLA':'x-vla','SmolVLA':'smolvla'}
NEED=('eid','policy','suite','group','category','variant','half','branch','success','success_step','steps','step_cost','seconds')
LOOK=('look_found','target_x','target_y','true_x','true_y')          # metres; needed in rows of the look branch
ROBOT=np.array([g[2]=='robot' for g in M.GROUPS]);TASK=np.array([M.SUITES.index(g[0])*10+g[1] for g in M.GROUPS]);assert len(G)==40

# ---- schedule, value, loss (any number of policies and groups)
def schedule(net,k=SLOTS):
    """Last axis: groups. The k groups with the highest net count get the step; none for net <= 0; groups tied across the last place share the places left equally. k None: every group with net > 0."""
    net=np.asarray(net,float);pos=net>0
    if k is None or k>=net.shape[-1]:return pos.astype(float)
    if k==0:return np.zeros(net.shape)
    cut=np.sort(net,-1)[...,::-1][...,k-1:k];above=net>cut;tied=net==cut
    return np.where(cut>0,above+tied*(k-above.sum(-1,keepdims=True))/tied.sum(-1,keepdims=True),pos).astype(float)
def ties(net,k=SLOTS):
    """How many places a tie decides, and which groups share them."""
    S=schedule(net,k);t=np.flatnonzero((S>0)&(S<1));return dict(places_used=round(float(S.sum()),9),places_decided_by_ties=int(round(S[t].sum())),tied_groups=[int(i) for i in t])
def pairs(n):return list(permutations(range(n),2))
def V_terms(g,S,share=SHARE):
    """Policies x groups: gain of the own schedule over an even spread of the budget. share: one number, or one per policy."""
    return g*(S-np.broadcast_to(np.asarray(share,float),(len(g),))[:,None])
def L_terms(g,S,PP=None):
    """Pairs x groups: loss of target b when the schedule comes from source a."""
    return np.stack([g[b]*(S[b]-S[a]) for a,b in (PP or pairs(len(g)))])
def draws(cluster,seed=SEED,n=N):
    """Weights n x groups: whole clusters (tasks) are drawn with replacement."""
    c=np.unique(cluster,return_inverse=True)[1];C=c.max()+1;w=np.zeros((n,C),int);np.add.at(w,(np.arange(n)[:,None],np.random.default_rng(seed).integers(0,C,(n,C))),1);return w[:,c]
ALL=draws(TASK)
def ci(x,W=None,keep=None):
    """Mean over groups times 100; 95 % interval (low, high) and 97.5 % interval (low975, high975), percentiles, schedules fixed."""
    x=np.asarray(x,float);W=ALL if W is None else W;keep=np.ones(len(x),bool) if keep is None else np.asarray(keep,bool)
    if not keep.any():return dict(estimate=0.,low=0.,high=0.,low975=0.,high975=0.)
    W=W*keep;size=W.sum(1);ok=size>0;q=np.percentile(100*(W[ok]@np.where(keep,x,0.))/size[ok],[2.5,97.5,1.25,98.75]);return dict(estimate=100*float(x[keep].mean()),low=float(q[0]),high=float(q[1]),low975=float(q[2]),high975=float(q[3]))
def VL(g,S,share=SHARE,W=None,keep=None):return dict(V=ci(V_terms(g,S,share).mean(0),W,keep),L=ci(L_terms(g,S).mean(0),W,keep))
def tie_range(g,nets,k=SLOTS):
    """Best and worst V and L over the ways to give the tied places to whole groups; both are sums over policies, so each policy is taken alone."""
    n,T=g.shape;out={}
    for q,C,const in (('V',g/n,-k/T*g.sum()/n),('L',(n*g-g.sum(0))/(n*(n-1)),0.)):
        lo=hi=const
        for c,net in zip(C,nets):
            S=schedule(net,k);i=ties(net,k);t=i['tied_groups'];m=i['places_decided_by_ties'];z=np.sort(c[t]);S[t]=0;fix=(S*c).sum();lo+=fix+z[:m].sum();hi+=fix+z[len(z)-m:].sum()
        out[q]=dict(worst=100*float(lo)/T,best=100*float(hi)/T)
    return out
def predicted(ns,nt,k=SLOTS):
    """Worst loss of the paper on the calibration counts, a group as one request: best total of the target with at most k groups minus its lowest total over the source's best sets (also sets that add groups worth 0 to the source)."""
    ns,nt=np.asarray(ns,int),np.asarray(nt,int);best=np.sort(nt.clip(0))[::-1][:k].sum();pos=np.flatnonzero(ns>0)
    if len(pos)>=k:cut=np.sort(ns[pos])[::-1][k-1];fix=np.flatnonzero(ns>cut);low=nt[fix].sum()+np.sort(nt[ns==cut])[:k-len(fix)].sum()
    else:low=nt[pos].sum()+np.sort(nt[ns==0].clip(None,0))[:k-len(pos)].sum()
    return int(best-low)
def spearman(x,y):
    r=lambda v:np.array([(np.asarray(v)<a).sum()+.5*((np.asarray(v)==a).sum()-1) for a in v],float);x,y=r(x),r(y);return float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else None

# ---- verdict
def verdict(V,L):
    """Table of the specification for one step, 95 % intervals. confirmed: the row 'holds' also with the 97.5 % intervals."""
    if V['low']<=0:row='no value'
    elif L['low']>0:row='holds'
    elif L['high']<2:row='schedules transfer'
    else:row='undecided'
    return dict(row=row,confirmed=row=='holds' and V['low975']>0 and L['low975']>0,loss_below_2=bool(row=='holds' and L['high']<2))
def overall(v):
    """v: step -> verdict(). 'holds' for both steps: 95 % each. For one step alone: 97.5 %, otherwise that step is undecided."""
    held=[s for s in v if v[s]['row']=='holds'];final={s:v[s]['row'] for s in v};note=''
    if len(held)==1 and len(v)>1 and not v[held[0]]['confirmed']:final[held[0]]='undecided';note=f'{held[0]}: passes with 95 % intervals but not with the 97.5 % intervals that one step alone needs'
    n=[s for s in final if final[s]=='holds'];return dict(per_step=final,claim='holds for both steps' if len(n)==len(v) else f'holds for {n[0]} only' if n else 'holds for no step',note=note)

# ---- records
def records(path):
    path=Path(path)
    if path.is_dir():return [json.loads(f.read_text()) for f in sorted(path.glob('*.json'))]
    f=gzip.open(path,'rt',encoding='utf8',newline='') if path.suffix=='.gz' else open(path,encoding='utf8',newline='')
    with f:return [json.loads(l) for l in f if l.strip()] if path.name.replace('.gz','').endswith('.jsonl') else list(csv.DictReader(f))
def num(x,kind=float):return None if x in ('',None) else kind(float(x))
# The released package includes the pre-run lists. Verify their bytes without the
# third-party simulator, which is needed only to regenerate the list independently.
LIST_SHA256 = {
    "trial": "73e6c280c83bfc689b3abf4f7ae09e3bccde7628458a0b901288b04b5ee7e338",
    "counted": "216ea6e49f7bf09b70e3818191dae41ccf44d0cad951df1f57119873e77abe70",
    "rerun": "83c862b195e0e8a934cac1997bb11c49482715641a29b04c6585d514a30699a6",
    "development": "954c4b013ceb56a1cf59ff0f9312779ea27f5371bd12f3f3f91a27cf1bf45e02"
}

def frozen(name, path=None):
    path = Path(path) if path else Path(__file__).parent / "lists" / (name + ".csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != LIST_SHA256[name]:
        raise ValueError(f"{name}: the list is not the one of make_list.py")
    return M.read(path)

def load(listing,data,name='counted',seal=True):
    """The checked rows {eid: row}, the list and the episodes without a result."""
    L=frozen(name,listing) if seal else M.read(listing)
    want={r['eid']:r for r in L};R={};bad=[]
    for e in records(data):
        # The public projection omits machine-dependent timing. Leave it missing.
        if {'commands_hash','weights_hash','state_hash','scene_hash'} <= e.keys():
            e.setdefault('seconds',None)
        i=e.get('eid');miss=[k for k in NEED if k not in e]+([k for k in LOOK if k not in e] if e.get('branch')=='look' else [])
        if i not in want or i in R or miss:bad.append((i,'not in the list' if i not in want else 'two rows' if i in R else f'fields missing: {miss}'));continue
        w=want[i];x={**e,**w};lim=int(w['limit'])
        for k in w:
            if k in e and str(e[k])!=w[k]:bad.append((i,f'{k} differs from the list'))
        try:
            x['success'],x['success_step'],x['steps'],x['step_cost']=(num(e[k],int) for k in ('success','success_step','steps','step_cost'));x['seconds']=num(e['seconds'])
            x['lost']=str(e.get('dropped') or 0) in ('1','True','true','1.0') or x['success'] is None
            if x['lost']:x['success']=0;x['success_step']=None
            elif not (x['success'] in (0,1) and 0<x['steps']<=lim and 0<=(x['step_cost'] or 0)<=x['steps'] and (x['success_step'] is None if not x['success'] else 0<(x['success_step'] or 0)<=x['steps']) and not (w['branch']=='none' and x['step_cost'])):bad.append((i,'impossible values'))
        except (TypeError,ValueError) as err:bad.append((i,repr(err)))
        R[i]=x
    if bad:raise SystemExit(f'{len(bad)} bad rows, nothing is computed. First: {bad[:5]}')
    open_=[i for i in want if i not in R]
    if open_:raise SystemExit(f'{len(open_)} of {len(L)} episodes have no row yet: nothing is computed. First: {open_[:5]}')
    code={str(x['code']) for x in R.values() if x.get('code') not in (None,'')};assert len(code)<2,('rows of different code versions',code);return R,L,[i for i in want if R[i]['lost']]
def tables(R,L):
    """Per half a policies x groups x starts array of rows per branch, in the order of the list."""
    X={}
    for r in L:X.setdefault((r['half'],r['policy'],r['group'],r['branch']),[]).append(R[r['eid']])
    return {h:{b:np.array([[X[h,p,g,b] for g in G] for p in P],object) for b in M.BRANCHES} for h in ('calibration','heldout')}
def field(A,f):return np.array([f(x) for x in A.ravel()]).reshape(A.shape)

# ---- one step
def analyse(inc_cal,inc_held,none_cal,lost=None,members=None):
    """inc_*: step minus no step, policies x groups x starts; none_cal: success without a step on the calibration starts. Everything about V and L of one step that needs nothing but these."""
    n=len(inc_cal);PP=pairs(n);net=inc_cal.sum(2);g=inc_held.mean(2);S=schedule(net);v,l=V_terms(g,S),L_terms(g,S,PP);nm=lambda a,b:f'{P[a]} -> {P[b]}';r={}
    V,L_=ci(v.mean(0)),ci(l.mean(0));r['main']=dict(V=V,L=L_,verdict=verdict(V,L_),V_by_policy={P[b]:ci(v[b]) for b in range(n)},L_by_pair={nm(a,b):ci(l[i]) for i,(a,b) in enumerate(PP)},L_by_target={P[b]:ci(l[[i for i,q in enumerate(PP) if q[1]==b]].mean(0)) for b in range(n)},L_by_source={P[a]:ci(l[[i for i,q in enumerate(PP) if q[0]==a]].mean(0)) for a in range(n)})
    sub={'without the pair of the last study':lambda a,b:{a,b}!={0,1},'different makers of the weights':lambda a,b:MAKER[P[a]]!=MAKER[P[b]],'different makers and different kinds of model':lambda a,b:MAKER[P[a]]!=MAKER[P[b]] and KIND[P[a]]!=KIND[P[b]],'only the pair of the last study':lambda a,b:{a,b}=={0,1}}
    r['L_pairs']={k:dict(pairs=len(i),**ci(l[i].mean(0))) for k,f in sub.items() for i in [[j for j,(a,b) in enumerate(PP) if f(a,b)]]}
    r['borrowed schedule minus even spread']=ci(np.mean([V_terms(g,S[[a]*n])[b] for a,b in PP],0));r['step always minus never']={P[b]:ci(g[b]) for b in range(n)}
    r['schedules']={P[b]:dict(net=dict(zip(G,map(int,net[b]))),given={G[i]:float(s) for i,s in enumerate(S[b]) if s},**{**ties(net[b]),'tied_groups':[G[i] for i in ties(net[b])['tied_groups']]}) for b in range(n)};r['ties, range']=tie_range(g,net)
    # categories: schedules of the main analysis, and schedules made inside the category (5 of its 20 groups)
    inside=np.zeros(S.shape)
    for c in (ROBOT,~ROBOT):inside[:,c]=schedule(net[:,c],5)
    r['categories']={M.CATS[c]:dict(same_schedule=VL(g,S,keep=k),schedule_within=VL(g,inside,keep=k)) for c,k in (('robot',ROBOT),('layout',~ROBOT))}
    # a schedule learned in one category, used in the other category of the same tasks (GROUPS alternates robot, layout)
    other=inside.reshape(n,-1,2)[...,::-1].reshape(n,-1);r['other category']={}
    for k,keep in (('robot -> layout',~ROBOT),('layout -> robot',ROBOT),('both directions',None)):r['other category'][k]=dict(V_of_other=ci(V_terms(g,other).mean(0),keep=keep),V_of_own=ci(V_terms(g,inside).mean(0),keep=keep),loss=ci((g*(inside-other)).mean(0),keep=keep))
    # budgets
    r['budgets']={}
    for k in (2,5,10,15,20,None):s=schedule(net,k);r['budgets']['no cap' if k is None else str(k)]=dict(**VL(g,s,s.mean(1) if k is None else k/len(G)),places_used=float(s.sum(1).mean()))
    # other ways to rank
    F=schedule((1-none_cal).sum(2));common=np.repeat(schedule(net.sum(0))[None],n,0);rest=np.stack([schedule(net.sum(0)-net[b]) for b in range(n)])
    r['ranked by own failures']=dict(**VL(g,F),loss_against_ranked_by_gain=ci((g*(S-F)).mean(0)));r['one common schedule']=dict(V=ci(V_terms(g,common).mean(0)),loss_against_own=ci((g*(S-common)).mean(0)),loss_against_own_when_the_target_is_left_out=ci((g*(S-rest)).mean(0)))
    # same policy, other calibration starts: how much is lost only because 8 starts are few
    rng=np.random.default_rng(SEED+1);ns=inc_cal.shape[2];z=np.stack([schedule(np.take_along_axis(inc_cal,np.broadcast_to(rng.integers(0,ns,(1,len(G),ns)),inc_cal.shape),2).sum(2)) for _ in range(NULL)])
    d=100*(g*(S-z)).mean((1,2));q=(g*(S-z.mean(0))).mean(0);r['same policy, calibration resampled']=dict(loss_mean=float(d.mean()),low=float(np.percentile(d,2.5)),high=float(np.percentile(d,97.5)),share_of_draws_at_least_L=float((d>=L_['estimate']).mean()),L_minus_this=ci(l.mean(0)-q))
    # intervals that also contain the draw of the calibration starts
    w=ALL[:NULL];tot=w.sum(1);vb=100*((V_terms(g,S)[None]+g*(z-S)).mean(1)*w).sum(1)/tot;c=(n*g-g.sum(0))/(n*(n-1));lb=100*((z*c).sum(1)*w).sum(1)/tot;r['interval with calibration resampled']={k:dict(low=float(a),high=float(b)) for k,x in (('V',vb),('L',lb)) for a,b in [np.percentile(x,[2.5,97.5])]}
    # paper formula
    pw=[100*predicted(net[a],net[b])/(len(G)*ns) for a,b in PP];pa=[100*float((net[b]*(S[b]-S[a])).sum())/(len(G)*ns) for a,b in PP];real=[100*float(x.mean()) for x in l]
    r['predicted against held-out loss']=dict(pairs={nm(a,b):dict(worst_case_formula=pw[i],calibration_loss=pa[i],held_out=real[i]) for i,(a,b) in enumerate(PP)},mean_worst_case_formula=float(np.mean(pw)),mean_calibration_loss=float(np.mean(pa)),mean_held_out=float(np.mean(real)),rank_correlation_formula=spearman(pw,real),rank_correlation_calibration_loss=spearman(pa,real))
    # sensitivity
    s={'even spread uses the places the own schedule really used':VL(g,S,S.mean(1)),'40 groups resampled one by one':VL(g,S,W=draws(np.arange(len(G))))}
    for x,u in enumerate(M.SUITES):s[f'only {u}']=VL(g,S,keep=TASK//10==x)
    if lost is not None:
        a,b=~lost[0],~lost[1];m=np.maximum(b.sum(2),1);use=(b.sum(2)>0).all(0);s['starts with a lost episode removed']=dict(**VL((inc_held*b).sum(2)/m,schedule((inc_cal*a).sum(2)),keep=use),starts_removed=int((~a).sum()+(~b).sum()))
    if members is not None and 1<len(members)<n:s[f'only the {len(members)} policies that met the gate']=VL(g[members],S[members])
    r['sensitivity']=s;return r

# ---- whole study
def study(R,L,lost=(),members=None):
    X=tables(R,L);ok={h:{b:field(X[h][b],lambda x:x['success']) for b in M.BRANCHES} for h in X};gone={h:{b:field(X[h][b],lambda x:x['lost']) for b in M.BRANCHES} for h in X};us={h:{b:field(X[h][b],lambda x:int(x['success'] and x['success_step']<=int(x['usual_limit']))) for b in M.BRANCHES} for h in X}
    H=X['heldout'];o=ok['heldout'];r=dict(steps={},starts=dict(calibration=8*len(G),heldout=10*len(G)),lost=list(lost))
    for s in STEPS:
        i={h:ok[h][s]-ok[h]['none'] for h in ok};r['steps'][s]=analyse(i['calibration'],i['heldout'],ok['calibration']['none'],[gone[h][s]|gone[h]['none'] for h in ('calibration','heldout')],members)
        u={h:us[h][s]-us[h]['none'] for h in us};r['steps'][s]['usual limits (220 and 280), schedules made again']=VL(u['heldout'].mean(2),schedule(u['calibration'].sum(2)))
    r['verdict']=overall({s:r['steps'][s]['main']['verdict'] for s in STEPS});r['success']={}
    for j,p in enumerate(P):
        z=dict(no_step=int(o['none'][j].sum()),no_step_usual_limit=int(us['heldout']['none'][j].sum()))
        for s in STEPS:d=o[s][j]-o['none'][j];S=np.array([r['steps'][s]['schedules'][p]['given'].get(g,0.) for g in G]);z[s]=dict(always=int(o[s][j].sum()),always_usual_limit=int(us['heldout'][s][j].sum()),rescued=int((d>0).sum()),broken=int((d<0).sum()),own_schedule_per_100=float(100*(o['none'][j].mean(1)+S*d.mean(1)).mean()))
        r['success'][p]=z
    # cost, held-out starts
    f=lambda A,k:np.array([np.nan if x[k] is None else x[k] for x in A.ravel()],float);mean=lambda x:None if not np.isfinite(x).any() else float(np.nanmean(x));r['cost']={}
    for j,p in enumerate(P):
        z={'none':dict(commands=mean(f(H['none'][j],'steps')),seconds=mean(f(H['none'][j],'seconds')))}
        for s in STEPS:c=f(H[s][j],'step_cost');z[s]=dict(commands=mean(f(H[s][j],'steps')),seconds=mean(f(H[s][j],'seconds')),share_where_the_step_ran=float((c>0).mean()),commands_of_the_step_where_it_ran=float(c[c>0].mean()) if (c>0).any() else None,share_of_limit=mean(np.where(c>0,c/f(H[s][j],'limit').astype(float),np.nan)))
        r['cost'][p]=z
    # localisation of the look, both halves
    r['look target']={}
    for j,p in enumerate(P):
        rows=[x for h in X for x in X[h]['look'][j].ravel()];q=Counter();err=[]
        for x in rows:
            t=[num(x[k]) for k in LOOK[1:]];found=str(x['look_found']) in ('1','True','true','1.0')
            if x['lost'] or None in t[2:]:q['unknown']+=1;continue
            e=float(np.hypot(t[0]-t[2],t[1]-t[3])) if found and None not in t[:2] else None;k='no target' if e is None else 'more than 3 cm off' if e>WRONG else 'right';q[k]+=1;q[k+', solved']+=x['success']
            if e is not None:err.append(100*e)
        r['look target'][p]=dict(starts=len(rows),**{k:q[k] for k in ('right','more than 3 cm off','no target','unknown','right, solved','more than 3 cm off, solved','no target, solved')},median_error_cm=float(np.median(err)) if err else None)
    # free check of repeatability: the restart branch equals the branch without a step until the restart
    r['same prefix']={}
    for j,p in enumerate(P):
        z=[(a,b) for h in X for a,b in zip(X[h]['none'][j].ravel(),X[h]['restart'][j].ravel()) if not (a['lost'] or b['lost'])];early=[(a,b) for a,b in z if any(x['success'] and x['success_step']<=int(x['restart_at']) for x in (a,b))];r['same prefix'][p]=dict(starts_solved_before_the_restart_in_either_branch=len(early),not_the_same_in_both=sum(a['success_step']!=b['success_step'] for a,b in early))
    return r
def rerun(first,again):
    """Share of outcomes that change between the trial and its repeat; whole blocks (40 starts x 5 policies of one branch) only."""
    out={}
    for b in M.BRANCHES:
        for p in P:
            z=[(first[i[:-1]+'0']['success'],x['success']) for i,x in again.items() if (x['policy'],x['branch'])==(p,b)]
            if z:out[f'{p}, {b}']=dict(starts=len(z),changed=sum(a!=c for a,c in z))
    return out

# ---- output
def table(r):
    f=lambda c:f"{c['estimate']:+.2f} [{c['low']:+.2f}, {c['high']:+.2f}]";n=lambda x,d=1:'' if x is None else f'{x:.{d}f}';o=['# Learned-policy study 2: results','','Written by analysis.py. Successes per 100 requests, 95 % intervals over 20 tasks with the schedules held fixed. Intervals do not contain the draw of the calibration starts, except where stated.','',f"**{r['verdict']['claim']}** ({'; '.join(f'{k}: {v}' for k,v in r['verdict']['per_step'].items())}). {r['verdict']['note']}",'']
    def tab(head,rows):o.extend(['| '+' | '.join(head)+' |','|---'*len(head)+'|']+['| '+' | '.join(map(str,x))+' |' for x in rows]+[''])
    D=r['steps'];two=lambda name,get:[name]+[get(D[s]) for s in STEPS];w=lambda c:f"{f(c)}, 97.5 %: [{c['low975']:+.2f}, {c['high975']:+.2f}]"
    tab(['Primary',*STEPS],[two('V',lambda d:w(d['main']['V'])),two('L, 20 pairs',lambda d:w(d['main']['L']))]);first=D['look']
    tab(['L of other sets of pairs',*STEPS],[two(f"{k} ({c['pairs']} pairs)",lambda d:f(d['L_pairs'][k])) for k,c in first['L_pairs'].items()]+[two('borrowed schedule minus even spread',lambda d:f(d['borrowed schedule minus even spread']))])
    tab(['Policy','V look','V restart','L as target, look','L as target, restart','L as source, look','L as source, restart'],[[p,*[f(D[s]['main'][k][p]) for k in ('V_by_policy','L_by_target','L_by_source') for s in STEPS]] for p in P]);tab(['Schedule from -> used on',*STEPS],[two(k,lambda d:f(d['main']['L_by_pair'][k])) for k in first['main']['L_by_pair']])
    o+=['## Successes on the 400 held-out starts per policy (in brackets at the usual limits)',''];tab(['Policy','no step','look always','look rescued/broken','restart always','restart rescued/broken','own look schedule per 100','own restart schedule per 100'],[[p,f"{z['no_step']} ({z['no_step_usual_limit']})",*[q for s in STEPS for q in (f"{z[s]['always']} ({z[s]['always_usual_limit']})",f"{z[s]['rescued']}/{z[s]['broken']}")],*[n(z[s]['own_schedule_per_100']) for s in STEPS]] for p,z in r['success'].items()])
    o+=['## Schedules',''];tab(['Policy',*[f'{s}: {q}' for s in STEPS for q in ('places used of 10','places decided by ties','groups sharing them')]],[[p,*[q for s in STEPS for z in [D[s]['schedules'][p]] for q in (n(z['places_used'],0),z['places_decided_by_ties'],len(z['tied_groups']))]] for p in P])
    for s in STEPS:t=D[s]['ties, range'];o+=[f"{s}, ties given to whole groups instead: V {t['V']['worst']:+.2f} to {t['V']['best']:+.2f}, L {t['L']['worst']:+.2f} to {t['L']['best']:+.2f} (description only).",'']
    o+=['## Planned secondary results (no verdict)','']
    for s in STEPS:
        d=D[s];rows=[]
        for k,c in d['categories'].items():rows+=[[f'{k}, same schedules',f(c['same_schedule']['V']),f(c['same_schedule']['L'])],[f'{k}, 5 of its 20 groups',f(c['schedule_within']['V']),f(c['schedule_within']['L'])]]
        rows+=[[f"budget {k} ({c['places_used']:.1f} places used)",f(c['V']),f(c['L'])] for k,c in d['budgets'].items()]+[['ranked by own failures',f(d['ranked by own failures']['V']),f(d['ranked by own failures']['L'])],['usual limits, schedules made again',*[f(d['usual limits (220 and 280), schedules made again'][k]) for k in 'VL']]]+[[k,f(c['V']),f(c['L'])] for k,c in d['sensitivity'].items()]
        i=d['interval with calibration resampled'];rows.append(['interval with calibration resampled too',*[f"[{i[k]['low']:+.2f}, {i[k]['high']:+.2f}]" for k in 'VL']]);o+=[f'### {s}',''];tab(['','V','L'],rows)
        c=d['one common schedule'];z=d['same policy, calibration resampled'];rows=[['ranked by failures instead of gains, loss',f(d['ranked by own failures']['loss_against_ranked_by_gain'])],['one common schedule, V',f(c['V'])],['one common schedule instead of the own, loss',f(c['loss_against_own'])],['common schedule of the other four, loss',f(c['loss_against_own_when_the_target_is_left_out'])],
            ['same policy, calibration resampled, loss (interval over draws)',f"{z['loss_mean']:+.2f} [{z['low']:+.2f}, {z['high']:+.2f}]"],['L minus that loss',f(z['L_minus_this'])],['share of draws with at least L',f"{z['share_of_draws_at_least_L']:.3f}"]]
        for k,c in d['other category'].items():rows+=[[f'{k}: V of the schedule from the other category',f(c['V_of_other'])],[f'{k}: V of the own category',f(c['V_of_own'])],[f'{k}: loss',f(c['loss'])]]
        tab(['','Result'],rows);q=d['predicted against held-out loss'];o+=[f"Predicted against held-out loss, 20 pairs that share policies and starts, exploratory: mean {q['mean_worst_case_formula']:.2f} (worst-case formula) and {q['mean_calibration_loss']:.2f} (calibration) against {q['mean_held_out']:.2f}; rank correlation {n(q['rank_correlation_formula'],2) or 'not defined'} and {n(q['rank_correlation_calibration_loss'],2) or 'not defined'}.",'']
    o+=['## Cost, held-out starts',''];tab(['Policy','Branch','commands','seconds','step ran in','commands of the step','share of the limit'],[[p,b,n(c['commands']),n(c['seconds']),*(('','','') if b=='none' else (f"{100*c['share_where_the_step_ran']:.0f} %",n(c['commands_of_the_step_where_it_ran']),'' if c['share_of_limit'] is None else f"{100*c['share_of_limit']:.0f} %"))] for p,z in r['cost'].items() for b,c in z.items()])
    o+=['## Target of the look (calibration and held out)',''];tab(['Policy','starts','right','more than 3 cm off','no target','no record','solved: right / off / none','median error, cm'],[[p,z['starts'],z['right'],z['more than 3 cm off'],z['no target'],z['unknown'],f"{z['right, solved']}/{z['more than 3 cm off, solved']}/{z['no target, solved']}",n(z['median_error_cm'],2)] for p,z in r['look target'].items()])
    o+=['## Repeatability',''];tab(['Policy','solved before the restart in either branch','success step not the same in both'],[[p,*z.values()] for p,z in r['same prefix'].items()])
    if r.get('rerun'):tab(['Repeat of trial starts','starts','outcome changed'],[[k,*z.values()] for k,z in r['rerun'].items()])
    o+=['## Episodes without a result, counted as failures','',f"{len(r['lost'])}: {', '.join(r['lost'])}" if r['lost'] else 'None.'];return '\n'.join(o)+'\n'
def write(r,R,L,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);t=json.dumps(r,indent=1,allow_nan=False)+'\n';(out/'result.json').write_text(t);(out/'table.md').write_text(table(json.loads(t)));k=list(dict.fromkeys([*L[0],*NEED,*LOOK,'dropped']))
    with open(out/'rows.csv','w',newline='') as f:
        w=csv.DictWriter(f,k,lineterminator='\n',extrasaction='ignore');w.writeheader()
        for x in L:e=R[x['eid']];w.writerow({**{q:('' if e.get(q) is None else e[q]) for q in k},'dropped':int(e['lost'])})
def main(argv=None):
    a=argparse.ArgumentParser();[a.add_argument(k) for k in ('list','data','out')];a.add_argument('--trial',nargs=2);a.add_argument('--rerun');a.add_argument('--gate');a=a.parse_args(argv);R,L,lost=load(a.list,a.data);members=None
    if a.gate:members=[P.index(p) for p,z in json.loads(Path(a.gate).read_text())['policies'].items() if z['meets']]
    r=study(R,L,lost,members)
    if a.rerun:
        assert a.trial,'--rerun needs --trial';again=records(a.rerun);plan=frozen('rerun');have={x['eid'] for x in again};blocks=[b for b in M.BRANCHES if {x['eid'] for x in plan if x['branch']==b}<=have];again={x['eid']:{**x,'success':num(x['success'],int) or 0} for x in again if x['branch'] in blocks};r['rerun']=rerun(load(*a.trial,name='trial')[0],again)
    write(r,R,L,a.out);return r
if __name__=='__main__':r=main();print(json.dumps(dict(verdict=r['verdict'],**{s:{k:r['steps'][s]['main'][k] for k in 'VL'} for s in STEPS}),indent=1))
