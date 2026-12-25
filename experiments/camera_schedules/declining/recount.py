"""Own recount of the declining ablation from rows.csv; starts not executed in D, d, f take the control's outcome."""
import csv,gzip,sys,numpy as np
from math import comb
R=list(csv.DictReader(gzip.open(sys.argv[1],"rt") if sys.argv[1].endswith(".gz") else open(sys.argv[1]))); X={}; M={}
for r in R:
    k=(r['arm'],r['variant_id']); assert k not in X; X[k]=int(r['success']); M.setdefault(r['variant_id'],r)
ids=sorted(M); ctl=dict(D='B',d='B',f='E')
def y(a,i): return X[(a,i)] if (a,i) in X else X[(ctl[a],i)]
Y={a:np.array([y(a,i) for i in ids]) for a in 'ABEFfDd'}; A=Y['A']==1
held=np.array([M[i]['heldout']=='1' for i in ids]); T=np.array([M[i]['base_task'] for i in ids]); U=np.unique(T)
print(len(ids),A.sum(),held.sum(),(A&held).sum(),len(U))
for a in 'BEFfDd': print(a,'ran',sum((a,i) in X for i in ids),'gained',int((~A&(Y[a]==1)).sum()),'lost',int((A&(Y[a]==0)).sum()),'total',int(Y[a].sum()))
g=np.random.default_rng(61)
def test(a,b,m,name):
    la=A&m&(Y[a]==0); lb=A&m&(Y[b]==0); p,q=int((la&~lb).sum()),int((lb&~la).sum()); n=p+q
    pv=min(1,2*sum(comb(n,k) for k in range(min(p,q)+1))/2**n) if n else 1
    num=np.array([(la[T==t].sum()-lb[T==t].sum()) for t in U]); den=np.array([(A&m)[T==t].sum() for t in U])
    w=g.integers(0,len(U),(20000,len(U))); bs=100*num[w].sum(1)/den[w].sum(1)
    print(name,int(la.sum()),int(lb.sum()),p,q,'%.3g'%pv,'%.2f [%.2f, %.2f]'%(100*num.sum()/den.sum(),*np.percentile(bs,[2.5,97.5])))
al=np.ones(len(ids),bool)
test('F','E',al,'F/E');test('F','E',held,'F/E held');test('F','E',~held,'F/E tuning');test('f','E',al,'f/E');test('E','B',al,'E/B');test('d','B',al,'d/B');test('D','B',al,'D/B')
