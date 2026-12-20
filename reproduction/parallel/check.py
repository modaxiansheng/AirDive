"""Reproduce the supplementary development panel, grouped timing and controller transitions."""
from pathlib import Path
import csv,json,io,argparse,hashlib,math
from collections import Counter
from statistics import median
from fractions import Fraction
H=Path(__file__).resolve().parent
def need(ok,reason):
    if not ok:raise ValueError(reason)
def data(path,h):
    b=path.read_bytes().replace(b'\r\n',b'\n')
    need(hashlib.sha256(b).hexdigest()==h,'changed '+path.name)
    return list(csv.DictReader(io.StringIO(b.decode('ascii'))))
def compute(loc=None):
    m=data(loc/'matched.csv' if loc else H.parent/'comparison/matched.csv','c7d044682bb082ff58f26aba2e26f23d45ce6268ab02cd3a3c5b8aaa891e3af7')
    g=data(loc/'groups.csv'if loc else H.parent/'allocation/groups.csv','d339d64d357c24201e63c1bbf195949920622744d2e6c318a03c9f7014e6ce89')
    p=data(H/'results.csv','a55cb097425c185819442d0ec409a0b4b2569abe9d883481078f606969857723')
    need(len(m)==len(g)==len(p)==54,'complete panel')
    rows=[]
    for i,(o,b,c)in enumerate(zip(m,g,p)):
        need(b['row']==c['row']==str(i),'crosswalk')
        z={k:int(v)for k,v in c.items()}
        z.update(dim=o['dimension'],site=b['group'],first=int(b['first_in_planned_batch']),old=int(o['revision_success']))
        need((z['site']=='D')==(z['process']<7)==(z['device']==0),'group mismatch')
        need(z['success']in (0,1)and z['changed_task_file']in (0,1),'nonbinary')
        need(0<=z['dispatch_us']<=z['change_us']<=z['feedback_us'],'timing order')
        z.update(early=int(z['feedback_us']<5000000))
        rows.append(z)
    for j in range(22):
        v=[r for r in rows if r['process']==j]
        need(len({r['device']for r in v})==1 and sum(x['first']for x in v)==1,'process')
        need(len(v)==4 if j<7 else len(v) in (1,2),'process size')
    need(len({r['device']for r in rows})==15,'devices')
    dims=['Generalization','Long-Horizon','Precision','Memory','Open']
    def group(rs):
        t=sorted(r['feedback_us']for r in rs)
        h=Fraction(95*(len(t)-1),100);a=int(h)
        return dict(n=len(t),median=median(t)/1e6,p95=float((t[a]+(h-a)*(t[a+1]-t[a]))/1000000),
             lo=t[a]/1e6,hi=t[a+1]/1e6,early=sum(r['early']for r in rs),success=sum(r['success']for r in rs),
             joint=sum(r['early']*r['success']for r in rs))
    groups={}
    for label in ('D','C'):
        sub=[r for r in rows if r['site']==label]
        for pos,k in [('first',1),('later',0),('all',None)]:
            groups[label+' '+pos]=group([r for r in sub if k is None or r['first']==k])
    groups['P all']=group(rows)
    bydim={key:group([r for r in rows if r['dim']==key])for key in dims}
    need([r['n']for r in bydim.values()]==[24,8,8,6,8],'weights')
    metric=lambda k:sum(Fraction(z[k],5*z['n'])for z in bydim.values())
    x=groups['P all'];late=sorted((r for r in rows if not r['early']),key=lambda r:r['feedback_us'])
    need(len(late)==2 and all(r['success']and not r['first']and r['site']=='C'for r in late),'late input identity')
    need(metric('success')>Fraction(3,5) and x['p95']<5 and x['early']>=52,'development criteria')
    transitions=lambda vals:dict(gain=sum(r['success']>r['old']for r in vals),loss=sum(r['success']<r['old']for r in vals),n=len(vals))
    counts={k:sum(r[k]for r in rows)for k in ('requests','cache_hits','calls','encoded','reused','geometry_queries','geometry_hits')}
    need(all(r['requests']==r['cache_hits']+r['calls'] for r in rows),'mask partition')
    need([r['reused']for r in rows if r['object_classification']]==[198],'concentration')
    need(list(counts.values())==[3389,289,3100,692,357,204,0],'reuse totals')
    counts['classify_objects_reused']=198
    return dict(counters=counts,groups=groups,dimensions=bydim,success_units=int(metric('success')*120),joint_units=int(metric('joint')*120),
                macro=str(metric('success')),joint=str(metric('joint')),late=late,
                changes=transitions(rows),edited=transitions([r for r in rows if r['changed_task_file']]))
def table(d):
    out=[]
    for k,x in d['groups'].items():
        s,pos=k.split()
        out.append(' & '.join([s,pos,*map(str,[x['n'],x['success'],x['early'],x['joint']]),f"{x['median']:.3f}",f"{x['p95']:.3f}"])+r'\\')
        if pos=='all'and s!='P':out.append(r'\midrule')
    return '\n'.join(out)
def plot(d):
    out=[r'\begin{tikzpicture}[x=1pt,y=1pt,font=\footnotesize\sffamily]'];a=out.append
    def txt(x,y,s,opt=''):
        a(rf'\node[{opt}] at ({x},{y}) {{{s}}};')
    f=lambda t:122+6.2*t
    for s in (0,5,10,20,30,40,50):
        a(rf'\draw[{"rust,dashed"if s==5 else "gridtone"}] ({f(s)},17)--({f(s)},69);')
        txt(f(s),7,str(s),'rust'if s==5 else '')
    txt(122,82,r'\textbf{Seconds since session start}','anchor=west')
    txt(0,82,r'\textbf{Late successes}','anchor=west')
    for rec,y,label in zip(d['late'],[55,30],['Tile game','Conveyor matching']):
        t0,t1,t2=[rec[k+'_us']/1e6 for k in ('dispatch','change','feedback')]
        x0,x1,x2=[f'{f(t):.3f}'for t in(t0,t1,t2)]
        txt(0,y,label,'anchor=west')
        a(rf'\draw[indigo!58,line width=2pt] ({x0},{y})--({x1},{y});')
        a(rf'\fill[indigo] ({x0},{y}) circle(2pt);')
        a(rf'\draw[seagreen,line width=1.3pt] ({x1},{y-5})--({x1},{y+5});')
        a(rf'\draw[seagreen,line width=2pt] ({x1},{y})--({x2},{y});')
        a(rf'\fill[seagreen] ({x2},{y}) circle(1.6pt);')
        txt(x2,y,f'{t2:.3f}','anchor=west,xshift=2pt,seagreen')
        txt(f'{(f(t0)+f(t1))/2:.3f}',y+6,f'{t1-t0:.3f} s to target change','anchor=south,indigo')
    a(r'\end{tikzpicture}')
    return '\n'.join(out)
def audit(tex=None,loc=None):
    d=compute(loc)
    if tex:
        raw=tex.read_text()
        need(table(d) in raw and plot(d)in raw,'table or chart')
        s=' '.join(raw.split())
        for x in ('26.235~s','4.286~s','3.381~s','35/54','33/54',r'57.50\%',r'63.33\%',f"{100*d['groups']['P all']['success']/54:.2f}"+r'\% pooled','33.344~s','52.617~s','3,389','289','3,100','692','357','198','204'):
            need(x in s,'missing statistic '+x)
    return d
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tex',type=Path)
    print(json.dumps(audit(p.parse_args().tex),indent=2,allow_nan=False))
