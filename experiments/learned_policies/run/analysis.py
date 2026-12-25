"""python analysis.py LIST DATA OUT : the analysis of RULES.md sections 3 to 6. Writes OUT/result.json, OUT/table.md, OUT/rows.csv. Refuses an incomplete run. No option changes a criterion.
Units: successes per 100 requests. Tasks are the 27 of make_list.PRO in that order; g(b,t) = look minus no look on the 18 held-out starts; S(b,t) = share of the budget given to task t, from the 12 calibration starts only."""
import csv,json,sys
from collections import Counter
from itertools import permutations
from pathlib import Path
import numpy as np
import make_list as M
P=('Geometry','Pi0.5','OpenVLA-OFT');FB=M.CONTROL;PAIRS=list(permutations(range(3),2));T=len(M.PRO);SLOTS=round(.25*T);SHARE=SLOTS/T;N=10000;SEED=20261227;WRONG=.03
assert (T,SLOTS)==(27,7)
CAL,HELD,NOISE,SPLIT=M.draw();name=lambda a,b:f'{P[a]} -> {P[b]}'

# ---- schedule, value, loss
def schedule(net,k=SLOTS):
    """The k tasks with the highest net count get a look; none for net <= 0; tasks tied across the last place share the places left over equally."""
    net=np.asarray(net,float);S=np.zeros(len(net));pos=np.flatnonzero(net>0);info=dict(slots_used=min(k,len(pos)),slots_decided_by_ties=0,tied_tasks=[])
    if len(pos)<=k:S[pos]=1;return S,info
    cut=np.sort(net[pos])[::-1][k-1];above=np.flatnonzero(net>cut);tied=np.flatnonzero(net==cut);rest=k-len(above);S[above]=1;S[tied]=rest/len(tied)
    if len(tied)>rest:info.update(slots_decided_by_ties=int(rest),tied_tasks=[int(i) for i in tied])
    return S,info
def terms(g,S,share=SHARE):
    """Per task: V for each policy, L for each ordered pair (source a, target b). g, S: policies x tasks. share: number, or one number per policy."""
    share=np.broadcast_to(np.asarray(share,float),(len(g),))
    return np.stack([g[b]*(S[b]-share[b]) for b in range(3)],1),np.stack([g[b]*(S[b]-S[a]) for a,b in PAIRS],1)
def tasks_drawn(kind=None):
    """Bootstrap: which tasks are drawn, as weights N x T. Whole tasks always; kind: None = all 27 together, 'suite' = inside each suite, 'scene' = Position and Task version of a scene together."""
    rng=np.random.default_rng(SEED);W=np.zeros((N,T),int);row=np.arange(N)[:,None]
    if kind=='scene':
        key=[(s.rsplit('_',1)[0],t) for s,t in M.PRO];G=sorted(set(key));member=np.array([[k==g for k in key] for g in G],int);w=np.zeros((N,len(G)),int);np.add.at(w,(row,rng.integers(0,len(G),(N,len(G)))),1);return w@member
    for group in ([list(range(T))] if kind is None else [[i for i,k in enumerate(M.PRO) if k[0]==s] for s in dict.fromkeys(s for s,_ in M.PRO)]):
        np.add.at(W,(row,np.array(group)[rng.integers(0,len(group),(N,len(group)))]),1)
    return W
ALL=tasks_drawn()
def ci(x,W=None,keep=None):
    """Mean over tasks times 100 with the 2.5 and 97.5 percentiles."""
    x=np.asarray(x,float);W=ALL if W is None else W
    if keep is not None:x=np.where(keep,x,0.);W=W*np.asarray(keep,int);n=int(np.sum(keep))
    else:n=T
    if not n:return dict(estimate=0.,low=0.,high=0.)
    size=W.sum(1);ok=size>0;d=100*(W[ok]@x)/size[ok];lo,hi=np.percentile(d,[2.5,97.5]);return dict(estimate=100*float(x.sum())/n,low=float(lo),high=float(hi))
def decide(V,L,vla):
    """Fixed table of RULES.md section 5: V first, then L. vla: mean L of the two directions between Pi0.5 and OpenVLA-OFT."""
    if V['low']<=0:return dict(row='V 下限 ≤ 0',text='安排没有价值，不谈迁移')
    if L['low']>0:
        who='学习型策略之间' if vla['low']>0 else '包含学习型策略的三个策略之间';text=f'成立：{who}，安排也不能随便换'
        if not vla['low']>0:text+='。两个 VLA 之间没有测出损失'
        if L['high']<2:text+='。有损失，但小于 2'
        return dict(row='V 下限 > 0，L 下限 > 0',text=text)
    if L['high']<2:return dict(row='V 下限 > 0，L 上限 < 2',text='推翻：安排可以迁移')
    return dict(row='其他',text='不确定，照实写，不追加起点')
def VL(g,S,share=SHARE,W=None,keep=None):
    v,l=terms(g,S,share);return dict(V=ci(v.mean(1),W,keep),L=ci(l.mean(1),W,keep))
def tie_range(g,nets,infos):
    """Best and worst V and L over the ways to give the tied places to whole tasks. Both are sums over policies, so each policy can be taken alone."""
    out={};cv=[g[b]/3 for b in range(3)];cl=[(2*g[c]-sum(g[b] for b in range(3) if b!=c))/6 for c in range(3)]
    for q,c,const in (('V',cv,-SHARE*sum(x.sum() for x in g)/3),('L',cl,0.)):
        lo=hi=const
        for x,net,i in zip(c,nets,infos):
            S,_=schedule(net)
            if i['tied_tasks']:
                t=np.array(i['tied_tasks']);k=i['slots_decided_by_ties'];S=S.copy();S[t]=0;z=np.sort(x[t]);lo+=z[:k].sum();hi+=z[-k:].sum()
            lo+=(S*x).sum();hi+=(S*x).sum()
        out[q]=dict(worst=100*float(lo)/T,best=100*float(hi)/T)
    return out
def predicted(ns,nt,k=SLOTS):
    """Worst loss D_st of the paper on the calibration counts, a task as one request: best total of the target with at most k tasks minus its lowest total over the source's best sets (also sets that add tasks worth 0 to the source)."""
    ns,nt=np.asarray(ns,int),np.asarray(nt,int);best=np.sort(nt.clip(0))[::-1][:k].sum();pos=np.flatnonzero(ns>0)
    if len(pos)>=k:cut=np.sort(ns[pos])[::-1][k-1];fix=np.flatnonzero(ns>cut);low=nt[fix].sum()+np.sort(nt[ns==cut])[:k-len(fix)].sum()
    else:low=nt[pos].sum()+np.sort(nt[ns==0].clip(None,0))[:k-len(pos)].sum()
    return int(best-low)
def spearman(x,y):
    r=lambda v:np.array([(np.asarray(v)<a).sum()+.5*((np.asarray(v)==a).sum()-1) for a in v],float);x,y=r(x),r(y);return float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else None

# ---- records
def load(listing,data):
    import common
    data=Path(data);L=common.rows(listing);assert M.same(M.build(),listing),'the list is not the one of make_list.py';M.check(M.build());seal=json.loads((data/'SEALED.json').read_text());assert seal['list']==common.digest(listing),'list and seal differ'
    R={};open_=[];dropped=[]
    for r in L:
        f=data/'out'/f"{r['eid']}.json"
        if f.exists():
            e=json.loads(f.read_text());assert all(str(e[k])==str(v) for k,v in r.items()) and e['success'] in (0,1),('row and list differ',r['eid']);assert e['code']==seal['code'],('row of another code',r['eid']);assert not (data/'drop'/f.name).exists();R[r['eid']]={**e,**r}
        elif (data/'drop'/f"{r['eid']}.json").exists():dropped.append(r['eid']);R[r['eid']]={**r,'success':0,'dropped':1}
        else:open_.append(r['eid'])
    if open_:raise SystemExit(f'{len(open_)} of {len(L)} episodes have no result yet: nothing is computed. First: {open_[:5]}')
    return L,R,dropped,seal
eid=lambda p,k,s,b,r=0:f"{M.SHORT[p]}-{k[0]}-t{k[1]}-s{s}-{b}-r{r}"

def analyse(R,dropped=(),shared=()):
    ok=lambda p,k,s,b,r=0:R[eid(p,k,s,b,r)]['success'];gone=set(dropped);shared={(a,int(b),int(c)) for a,b,c in shared};ALLP=P+(FB,)
    Y={p:{h:np.array([[[ok(p,k,s,b) for b in ('initial','look')] for s in D[k]] for k in M.PRO],int) for h,D in (('cal',CAL),('held',HELD))} for p in ALLP}      # tasks x starts x (no look, look)
    inc={p:{h:Y[p][h][...,1]-Y[p][h][...,0] for h in Y[p]} for p in ALLP};net={p:inc[p]['cal'].sum(1) for p in ALLP};G={p:inc[p]['held'].mean(1) for p in ALLP};SI={p:schedule(net[p]) for p in ALLP}
    g=np.stack([G[p] for p in P]);S=np.stack([SI[p][0] for p in P]);infos=[SI[p][1] for p in P];v,l=terms(g,S);res={}
    three=[('VLA 对 VLA',[i for i,(a,b) in enumerate(PAIRS) if a and b]),('程序对 VLA',[i for i,(a,b) in enumerate(PAIRS) if not a]),('VLA 对程序',[i for i,(a,b) in enumerate(PAIRS) if not b])]
    V,L=ci(v.mean(1)),ci(l.mean(1));group={n:ci(l[:,i].mean(1)) for n,i in three}
    res['main']=dict(V=V,L=L,decision=decide(V,L,group['VLA 对 VLA']),V_by_policy={P[b]:ci(v[:,b]) for b in range(3)},L_by_pair={name(a,b):ci(l[:,i]) for i,(a,b) in enumerate(PAIRS)},L_groups=group,
        note='区间只反映留出任务的抽样，不含校准抽样的不确定性（安排固定不变）。')
    res['schedules']={p:dict(net={f'{k[0]}/{k[1]}':int(n) for k,n in zip(M.PRO,net[p])},given={f'{k[0]}/{k[1]}':float(s) for k,s in zip(M.PRO,SI[p][0]) if s},**{**SI[p][1],'tied_tasks':['%s/%d'%M.PRO[i] for i in SI[p][1]['tied_tasks']]}) for p in ALLP}
    res['ties']=dict(slots_decided_by_ties={p:SI[p][1]['slots_decided_by_ties'] for p in P},range=tie_range(g,[net[p] for p in P],infos))
    res['success']={p:dict(starts=T*18,no_look=int(Y[p]['held'][...,0].sum()),look=int(Y[p]['held'][...,1].sum()),rescued=int((inc[p]['held']>0).sum()),broken=int((inc[p]['held']<0).sum()),
        always_minus_never=ci(G[p]),own_schedule_per_100=float(100*(Y[p]['held'][...,0].mean(1)+G[p]*SI[p][0]).mean()),calibration=dict(no_look=int(Y[p]['cal'][...,0].sum()),look=int(Y[p]['cal'][...,1].sum()),rescued=int((inc[p]['cal']>0).sum()),broken=int((inc[p]['cal']<0).sum()))) for p in ALLP}
    # control: Geometry and its feedback-corrected version exchange schedules
    a,b=G['Geometry'],G[FB];x,y=SI['Geometry'][0],SI[FB][0];d1,d2=a*(x-y),b*(y-x);res['control']={f'{FB} -> Geometry':ci(d1),f'Geometry -> {FB}':ci(d2),'mean':ci((d1+d2)/2),f'V {FB}':ci(b*(y-SHARE)),'tasks_with_another_share':int((x!=y).sum())}
    # noise: reruns of the same branch
    res['noise_reruns']={}
    for p in P:
        z={b:np.array([[ok(p,k,s,b,r) for r in (0,1,2)] for k in M.PRO for s in NOISE[k]]) for b in ('initial','look')};q={}
        for b,w in z.items():q[b]=dict(starts=len(w),changed_between_two_runs=float(np.mean([(w[:,i]!=w[:,j]).mean() for i,j in ((0,1),(0,2),(1,2))])),changed_in_any=int((w.min(1)!=w.max(1)).sum()),successes=[int(n) for n in w.sum(0)])
        q['look against no look, same run']=float((z['look']!=z['initial']).mean());res['noise_reruns'][p]=q
    # noise: schedules from two halves of the calibration starts (first and last 6 of the drawn order)
    res['noise_half_calibration']={};half=[]
    for p,gp in zip(P,g):
        A,B=(schedule(inc[p]['cal'][:,s].sum(1))[0] for s in (slice(0,6),slice(6,12)));d=gp*(A-B);c=ci(d);half.append(abs(c['estimate']))
        res['noise_half_calibration'][p]=dict(first_half_own_second_used=c,second_half_own_first_used=ci(-d),size=abs(c['estimate']),places_moved=float(abs(A-B).sum()/2),loss_against_all_12=[ci(gp*(SI[p][0]-X)) for X in (A,B)])
    res['noise_half_calibration']['mean size']=float(np.mean(half));res['noise_half_calibration']['note']='两个方向在同一批留出起点上互为相反数，期望为 0；看大小，不看符号。'
    # split control
    res['split']={}
    for p in P[1:]:
        z=[np.array([[ok(p,k,s,b) for s in SPLIT[k]] for k in M.PRO],object) for b in ('initial','look','split')];f=[np.concatenate([np.array(q) for q in x]).astype(int) for x in z];pair=lambda i,j:dict(won=int((f[i]>f[j]).sum()),lost=int((f[i]<f[j]).sum()))
        off=[wrong(R.get(eid(p,k,s,b))) for b in ('look','split') for k in M.PRO for s in SPLIT[k]];res['split'][p]=dict(starts=len(f[0]),no_look=int(f[0].sum()),look=int(f[1].sum()),first_picture=int(f[2].sum()),
            **{'look against no look':pair(1,0),'first picture against no look':pair(2,0),'look against first picture':pair(1,2)},target_wrong_or_missing=dict(look=sum(o is True for o in off[:120]),first_picture=sum(o is True for o in off[120:])))
    # paper formula, six pairs, exploratory
    pred=[predicted(net[P[a]],net[P[b]]) for a,b in PAIRS];real=[100*float(l[:,i].mean()) for i in range(6)];res['paper_formula']=dict(note='只有六对，只作探索',predicted_worst_loss_calibration_counts={name(a,b):d for (a,b),d in zip(PAIRS,pred)},rank_correlation=spearman(pred,real))
    # sensitivity, none changes the decision
    def masked(keep,recut):
        """keep(p,k,s): is this start used. Tasks without a start left are left out of the mean."""
        mk={p:{h:np.array([[keep(p,k,s) for s in D[k]] for k in M.PRO]) for h,D in (('cal',CAL),('held',HELD))} for p in P};n=np.stack([mk[p]['held'].sum(1) for p in P]);gg=np.stack([(inc[p]['held']*mk[p]['held']).sum(1) for p in P])/np.maximum(n,1)
        SS=np.stack([schedule((inc[p]['cal']*mk[p]['cal']).sum(1))[0] for p in P]) if recut else S;use=(n>0).all(0);return dict(VL(gg,SS,keep=use),heldout_starts=[int(q) for q in n.sum(1)],tasks=int(use.sum()))
    lost=lambda p,k,s:any(eid(p,k,s,b) in gone for b in ('initial','look'));obj=np.array(['object' in s for s,_ in M.PRO]);sen={}
    sen['均匀分配改用自己安排实际花掉的次数']=VL(g,S,share=S.sum(1)/T)
    sen['重抽样按套件分层']=VL(g,S,W=tasks_drawn('suite'));sen['同一场景的 Position/Task 并成一组重抽样']=VL(g,S,W=tasks_drawn('scene'))
    sen['去掉与 camera_transfer 重合的留出起点（安排不变）']=masked(lambda p,k,s:(*k,s) not in shared,False)
    sen['校准和留出都去掉与 camera_transfer 重合的起点（重定安排）']=masked(lambda p,k,s:(*k,s) not in shared,True)
    sen['只算 Object 的 7 个任务']=VL(g,S,keep=obj);sen['只算 Spatial 的 20 个任务']=VL(g,S,keep=~obj)
    sen['任一分支缺结果的起点两支都去掉']=masked(lambda p,k,s:not lost(p,k,s),True);res['sensitivity']=sen
    # target of the overhead look against the true place of the requested object
    loc={}
    for p in P[1:]+('Geometry',):
        ref=P[2];w=[(k,s,wrong(R[eid(p,k,s,'look')],R[eid(ref,k,s,'look')].get('true_xyz'))) for k in M.PRO for D in (CAL,HELD) for s in D[k]]
        loc[p]=dict(starts=len(w),wrong_or_missing=sum(o is True for *_,o in w),unknown=sum(o is None for *_,o in w),which=[f'{k[0]}/{k[1]}/{s}' for k,s,o in w if o is True])
    res['look_target_more_than_3_cm_off']=loc;res['dropped_counted_as_failures']=sorted(gone);return res
def wrong(e,true=None):
    """True: the look gave no target or one more than 3 cm (x, y) from the requested object. None: no record."""
    if not e or e.get('dropped'):return None
    if e['policy'] in P[1:]:
        true=e.get('true_xyz');q=e['look'].get('target') if e.get('look') else None
        if not e.get('look') or true is None:return None
    else:
        plan=e.get('plan') or {};q=plan.get('source') if plan.get('source') is not None else plan.get('pick')
        if true is None:return None
    return True if q is None else bool(np.hypot(q[0]-true[0],q[1]-true[1])>WRONG)

# ---- output
def plain(o):
    if isinstance(o,np.generic):return o.item()
    if isinstance(o,np.ndarray):return o.tolist()
    raise TypeError(type(o))
def table(r):
    f=lambda c:f"{c['estimate']:+.2f}（{c['low']:+.2f} 至 {c['high']:+.2f}）";m=r['main'];o=[]
    def tab(head,rows):o.extend(['| '+' | '.join(head)+' |','|---'*len(head)+'|']+['| '+' | '.join(map(str,x))+' |' for x in rows]+[''])
    o+=['# 学习型策略正式实验：结果表','','由 `run/analysis.py` 生成。单位：每 100 个请求的成功数，括号内为 95% 区间。',m['note'],'',f"**判定：{m['decision']['text']}**（{m['decision']['row']}）",'']
    tab(['指标','结果'],[['安排价值 V',f(m['V'])],['迁移损失 L',f(m['L'])]]+[[f'V：{p}',f(c)] for p,c in m['V_by_policy'].items()]+[[f'L：{p}（安排来自 -> 用在）',f(c)] for p,c in m['L_by_pair'].items()]+[[f'平均 L：{p}',f(c)] for p,c in m['L_groups'].items()])
    o+=['## 留出起点上的成功数',''];tab(['策略','起点','不看','看','救回','弄坏','都看减都不看','按自己的安排，每 100 个'],[[p,s['starts'],s['no_look'],s['look'],s['rescued'],s['broken'],f(s['always_minus_never']),f"{s['own_schedule_per_100']:.2f}"] for p,s in r['success'].items()])
    o+=['## 名额和并列',''];tab(['策略','用掉名额（共 7）','由并列决定的名额','并列任务数'],[[p,s['slots_used'],s['slots_decided_by_ties'],len(s['tied_tasks'])] for p,s in r['schedules'].items()])
    t=r['ties']['range'];o+=[f"并列换一种整任务分法：V 最坏 {t['V']['worst']:+.2f}，最好 {t['V']['best']:+.2f}；L 最小 {t['L']['worst']:+.2f}，最大 {t['L']['best']:+.2f}。只作描述。",'']
    o+=['## 运动控制对照（预计接近 0）',''];tab(['方向','结果'],[[k,f(c) if isinstance(c,dict) else c] for k,c in r['control'].items()])
    o+=['## 噪声',''];tab(['策略','分支','起点','两次之间结果改变','三次不全相同','成功数 r0/r1/r2'],[[p,{'initial':'不看','look':'看'}[b],q[b]['starts'],f"{100*q[b]['changed_between_two_runs']:.1f}%",q[b]['changed_in_any'],'/'.join(map(str,q[b]['successes']))] for p,q in r['noise_reruns'].items() for b in ('initial','look')])
    tab(['策略','一半校准起点定的安排换成另一半的','大小','换了几个名额'],[[p,f(q['first_half_own_second_used']),f"{q['size']:.2f}",f"{q['places_moved']:.2f}"] for p,q in r['noise_half_calibration'].items() if p in P]);o+=[r['noise_half_calibration']['note']+f" 三个策略平均大小 {r['noise_half_calibration']['mean size']:.2f}，与 L = {m['L']['estimate']:+.2f} 对照看。",'']
    o+=['## 拆分对照（同一批起点）',''];w=lambda c:f"{c['won']}/{c['lost']}";tab(['策略','起点','不看','看','初始画面定位再送手','看对不看 得/失','初始画面对不看 得/失','看对初始画面 得/失','目标错或缺：看/初始画面'],[[p,q['starts'],q['no_look'],q['look'],q['first_picture'],w(q['look against no look']),w(q['first picture against no look']),w(q['look against first picture']),f"{q['target_wrong_or_missing']['look']}/{q['target_wrong_or_missing']['first_picture']}"] for p,q in r['split'].items()])
    q=r['paper_formula'];o+=['## 论文公式（只有六对，只作探索）',''];tab(['安排来自 -> 用在','校准起点上的最坏损失（局数）','实测 L'],[[k,d,f(m['L_by_pair'][k])] for k,d in q['predicted_worst_loss_calibration_counts'].items()]);o+=['秩相关：'+('无法计算（全部相同）' if q['rank_correlation'] is None else f"{q['rank_correlation']:.2f}"),'']
    o+=['## 敏感性（不改判定）',''];tab(['做法','V','L'],[[k,f(c['V']),f(c['L'])] for k,c in r['sensitivity'].items()])
    o+=['## 俯视定位',''];tab(['策略','起点','目标缺失或偏离超过 3 厘米','没有记录'],[[p,q['starts'],q['wrong_or_missing'],q['unknown']] for p,q in r['look_target_more_than_3_cm_off'].items()])
    d=r['dropped_counted_as_failures'];o+=['## 没有结果、按失败算的局','','无。' if not d else f'{len(d)} 局：'+'、'.join(d),'','与 camera_transfer 重合的起点：校准 %d/324，留出 %d/486。Geometry 在这些起点上的结果先于本实验已知。'%tuple(r['shared_starts'])];return '\n'.join(o)+'\n'
def write(r,L,R,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);text=json.dumps(r,ensure_ascii=False,indent=1,default=plain,allow_nan=False);md=table(json.loads(text));keys=list(L[0])
    more=['success','dropped','steps','look_steps','arm','failure','error','machine','host','card','gpu','renderer','attempt','reset_s','policy_s','run_s','true_name','time','code']
    with open(out/'rows.csv','w',newline='',encoding='utf8') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(keys+more+['target_x','target_y','true_x','true_y'])
        for x in L:
            e=R[x['eid']];t=(e.get('look') or {}).get('target') or ['',''];u=e.get('true_xyz') or ['',''];w.writerow([x[k] for k in keys]+[('' if e.get(k) is None else e[k]) if k!='dropped' else e.get(k,0) for k in more]+[*t[:2],*u[:2]])
    (out/'result.json').write_text(text+'\n',encoding='utf8');(out/'table.md').write_text(md,encoding='utf8')
def main(listing,data,out,overlap):
    L,R,dropped,seal=load(listing,data);O=json.loads(Path(overlap).read_text());r=analyse(R,dropped,O['shared starts']);r['shared_starts']=[O['calibration']['shared'],O['heldout']['shared']];r['seal']=seal;r['episodes']=dict(Counter(x['purpose'] for x in L));r['second_attempts']=sorted(e for e,x in R.items() if x.get('attempt')==2);write(r,L,R,out);return r
if __name__=='__main__':r=main(*sys.argv[1:4],Path(sys.argv[1]).resolve().with_name('overlap.json'));print(json.dumps(r['main'],ensure_ascii=False,indent=1))
