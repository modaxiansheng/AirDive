"""Regroup B by planned allocation. No timings from a new run are consumed."""
from pathlib import Path
import argparse,csv,hashlib,io,json,math
from fractions import Fraction
HERE=Path(__file__).resolve().parent
def need(ok,why):
    if not ok:raise ValueError(why)
def read(path,digest):
    raw=path.read_bytes().replace(b'\r\n',b'\n')
    need(hashlib.sha256(raw).hexdigest()==digest,'source changed')
    return list(csv.DictReader(io.StringIO(raw.decode('utf8'))))
def compute(matched=None):
    rows=read(matched or HERE.parent/'comparison/matched.csv','c7d044682bb082ff58f26aba2e26f23d45ce6268ab02cd3a3c5b8aaa891e3af7')
    groups=read(HERE/'groups.csv','d339d64d357c24201e63c1bbf195949920622744d2e6c318a03c9f7014e6ce89')
    need(len(rows)==len(groups)==54 and [int(g['row'])for g in groups]==list(range(54)),'crosswalk')
    stats={}
    for label in ('D','C','All'):
        use=[dict(r,**g)for r,g in zip(rows,groups)if g['group']==label or label=='All']
        times=sorted(int(r['revision_feedback_us'])for r in use)
        def q(p):
            h=(len(times)-1)*p
            a=math.floor(h);w=h-a
            return float(((1-w)*times[a]+w*times[a+1])/1000000)
        n=len(times);k=(n-1)*95//100
        s=dict(n=n,median=q(Fraction(1,2)),p95=q(Fraction(95,100)),early=sum(t<5000000 for t in times),
               rank=1+(n-1)*.95,lo=times[k]/1e6,hi=times[k+1]/1e6,
               first=sum(int(x['first_in_planned_batch'])for x in use),
               dims=[sum(x['dimension']==d for x in use) for d in ['Generalization','Long-Horizon','Precision','Memory','Open']],
               success=sum(int(x['revision_success'])for x in use),seconds=[t/1e6 for t in times])
        s['weight']=sum(x*y for x,y in zip(s['dims'],(1,3,3,4,3)))
        stats[label]=s
    need([(r['n'],r['early'],r['first'],r['weight'])for r in stats.values()]==[(28,28,7,66),(26,24,15,54),(54,52,22,120)],'denominators')
    return stats
def plot(stats):
    out=[r'\begin{tikzpicture}[x=1pt,y=1pt,font=\footnotesize\sffamily]']
    a=out.append
    def node(x,y,value,opt=''):
        a(rf'\node[{opt}] at ({x},{y}) {{{value}}};')
    x=lambda t:55+240*math.log(t/0.5)/math.log(120)
    a(r'\fill[black!4] (0,22) rectangle (478,46);')
    node(1,109,r'\textbf{Inputs}', 'anchor=west')
    node(55,109,r'\textbf{Feedback time (s)} \enspace log scale','anchor=west')
    for j,v in zip((329,393,452),('Median','P95','Early')):
        node(j,109,r'\textbf{'+v+'}')
    for v in (0.5,1,2,5,10,20,50):
        xv=f'{x(v):.3f}'
        style='rust,dashed,line width=.85pt' if v==5 else 'gridtone,line width=.4pt'
        a(rf'\draw[{style}] ({xv},19)--({xv},98);')
        node(xv,10,str(v),'rust' if v==5 else '')
    for (key,z),y,col in zip(stats.items(),(85,59,34),('indigo','seagreen','black!73')):
        node(1,y,r'\textbf{'+key+'}',f'anchor=west,{col}')
        node(45,y,str(z['n']),'anchor=east,black!68')
        for j,v in zip((329,393,452),(f"{z['median']:.3f}",r'\textbf{'+f"{z['p95']:.3f}"+'}',f"{z['early']}/{z['n']}")):
            node(j,y,v)
        pts=[]
        for t in z['seconds']:
            xv=x(t)
            yy=next(y+k*3.0 for k in (0,1,-1,2,-2,3,-3,4,-4) if all(math.hypot(xv-u,y+k*3.0-v)>=2.93 for u,v in pts))
            need(abs(yy-y)<=9,'vertical packing')
            pts.append((xv,yy))
            a(rf'\fill[{col}] ({xv:.3f},{yy:.1f}) circle(1.35pt);')
        a(rf"\draw[{col},line width=1.05pt] ({x(z['p95']):.3f},{y-10})--++(0,20);")
    a(r'\draw[gridtone] (1,99)--(478,99);')
    a(r'\end{tikzpicture}')
    return '\n'.join(out)
def audit(tex=None,matched=None):
    stats=compute(matched)
    if tex:
        raw=tex.read_text()
        figure=raw.split('% BEGIN ALLOCATION\n')[1].split('\n% END ALLOCATION')[0]
        need(figure==plot(stats),'allocation plot changed')
        for d,z in stats.items():
            row=' & '.join([d,*map(str,z['dims']),str(z['weight']),str(z['first'])+'/'+str(z['n']),f"{z['rank']:.2f}",f"{z['lo']:.3f}",f"{z['hi']:.3f}"])+r'\\'
            need(row in raw,'allocation table '+d)
        for v in stats.values(): need(f"{v['p95']:.3f}~s"in raw,'P95 in body')
    return {k:{a:b for a,b in v.items()if a!='seconds'} for k,v in stats.items()}
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tex',type=Path)
    print(json.dumps(audit(p.parse_args().tex),indent=2))
