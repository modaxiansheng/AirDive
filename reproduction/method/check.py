"""Reconstruct Figure 3b and verify grouped routes using the anonymized development records."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,csv,hashlib,io,json
H=Path(__file__).resolve().parent
def test(ok,message):
    if not ok:raise ValueError(message)
def read(path,pin):
    b=path.read_bytes().replace(b'\r\n',b'\n')
    test(hashlib.sha256(b).hexdigest()==pin,'changed '+path.name)
    return [{k:int(v)for k,v in row.items()}for row in csv.DictReader(io.StringIO(b.decode('ascii')))]
def compute(records=None):
    rows=read(records or H.parent/'parallel/results.csv','a55cb097425c185819442d0ec409a0b4b2569abe9d883481078f606969857723')
    routes=read(H/'routes.csv','089b88288db9d48e3512ec4fd23ba0999ad51aa74981f164c7d7cc69ec0f0ee8')
    groups=defaultdict(list);programs=set();hits=Counter();query=0
    test(len(routes)==len(rows)==54,'incomplete roster')
    for i,(r,s) in enumerate(zip(routes,rows)):
        test(r['row']==s['row']==i and r['exact_input']==1,'input correspondence')
        groups[r['task_code']].append(r)
        programs.add(r['program_code'])
        test(s['requests']==s['cache_hits']+s['calls'],'mask accounting')
        if s['requests']:
            query+=1
            hits[int(s['cache_hits']>0),int(s['reused']>0)]+=1
        else:
            test(s['reused']==s['encoded']==0,'no mask requests')
    for g in groups.values():
        test(len({x['program_code'] for x in g})==1,'same task and program')
        test(sorted(x['randomized'] for x in g) in ([0],[0,1]) and sum(x['roster_entries']for x in g)==150,'task scope')
    test(len(groups)==len(programs)==42,'program count')
    a,b,c,d=[hits[k]for k in ((1,1),(1,0),(0,1),(0,0))]
    test(query==a+b+c+d==46 and (a,b,c,d)==(15,12,2,17),'incidence')
    return dict(queried=query,no_query=len(rows)-query,matrix=[[a,b,a+b],[c,d,c+d],[a+c,b+d,query]],
                either=a+b+c,programs=len(programs),pairs=sum(len(x)==2 for x in groups.values()),
                roster=sum(x['roster_entries']for x in routes),exact_inputs=sum(x['exact_input']for x in routes))
def plot(d):
    out=[r'\node[head] at (249,161){(b) Which episodes reused perception?};',
         r'\node[anchor=west] at (249,146){Run P $\cdot$ '+str(d['queried'])+
         ' episodes queried SAM 3, '+str(d['no_query'])+' made no query.};',
         r'\node[tit,text=indigo] at (249,120){Mask result};',
         r'\node[font=\sffamily\bfseries\footnotesize,text=seagreen] at (379,133){Image features};',
         r'\draw[seagreen!65,line width=.55pt] (322,127) -- (437,127);']
    a=out.append
    for x,t in zip((349,408,459),('Reused','No reuse','Total')):
        a(rf'\node at ({x},120){{{t}}};')
    a(r'\draw[gridtone] (249,113) -- (477,113) (249,78) -- (477,78);')
    for row,y,txt in zip(d['matrix'],(104,87,68),('Reused','No reuse','Total')):
        a(rf'\node[anchor=west] at (249,{y}){{{txt}}};')
        for x,v in zip((349,408,459),row):
            opt='black!85'
            if y>78 and x<440:
                col={(349,104):'seagreen!19',(408,104):'indigo!10',(349,87):'rust!19',(408,87):'black!5'}[x,y]
                a(rf'\fill[{col},rounded corners=1.5pt] ({x-27},{y-7}) rectangle ({x+27},{y+7});')
                if (x,y)==(349,87):opt='rust'
            a(rf'\node[font=\sffamily\bfseries\footnotesize,text={opt}] at ({x},{y}){{{v}}};')
    return '\n'.join(out)
def audit(tex=None,records=None):
    d=compute(records)
    if tex:
        raw=tex.read_text()
        method=raw.split('% BEGIN METHOD\n')[1].split('% END METHOD')[0]
        test(plot(d) in method,'Figure 3b cells')
        flat=' '.join(raw.split())
        for phrase in ('42 fixed programs','12 pairs','all 54 development inputs','6,300 fresh verdicts','earlier records for at least 43',
                       '15 episodes reused both','12 reused only mask results','two reused only image features','17 reused neither'):
            test(phrase in flat,'missing scope or count '+phrase)
    return d
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tex',type=Path)
    print(json.dumps(audit(p.parse_args().tex),indent=2))
