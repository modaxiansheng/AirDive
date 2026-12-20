"""Check the scoring plan and the arithmetic of the published comparisons."""
import argparse,csv,hashlib,io,json,statistics
from pathlib import Path
from fractions import Fraction
D=Path(__file__).resolve().parent
def check(condition,msg):
    if not condition:raise ValueError(msg)
def rows(name,digest):
    b=(D/name).read_bytes().replace(b'\r\n',b'\n')
    check(hashlib.sha256(b).hexdigest()==digest,name)
    return list(csv.DictReader(io.StringIO(b.decode('ascii'))))
def audit(tex):
    counts=rows('plan.csv','fc0dfe5ae116020b50b73322d4edaee92cb91d4cde9cc1a5a0c74a8b520cb3c1')
    reserves=rows('reserves.csv','8730d33917a65d8f25f2612e34015aa3afe056f7629f713798eca2cdda904721')
    external=rows('public.csv','d8689d5a82b11a586dfece2a2b85eff44ecf9dfe3ffae8ebd5148849dd400215')
    n={r['dimension']:int(r['slots_per_seed'])for r in counts}
    w={r['dimension']:int(r['weight'])for r in counts}
    check(len(n)==5 and sum(n.values())==2100,'slot count')
    check(sum(int(r['tasks'])for r in counts)==42 and sum(int(r['configs'])for r in counts)==54,'configurations')
    for r in counts:
        d=r['dimension'];t=int(r['tasks'])
        check(t*50==n[d] and 3*w[d]*n[d]==3600,'dimension denominator')
        check(int(r['configs'])==t*(2 if d=='Generalization'else 1),'task split')
    check(w['Memory']==2*w['Generalization']==4,'task ratio')
    for r in reserves:
        check(int(r['first_layout'])==50 and int(r['last_layout'])==49+int(r['per_seed']),'reserve sequence')
    check([int(r['per_seed'])for r in reserves]==[15,15,25],'reserve counts')
    data={}
    for r in external:
        s=r['source'];seed=r['seed']
        group=data.setdefault(s,{})
        check(seed not in group,'duplicate seed')
        wins={d:int(r[d])for d in n}
        check(all(0<=wins[d]<=n[d] for d in n),'wins')
        macro=sum(Fraction(wins[d],n[d])for d in n)/5
        check(macro==Fraction(sum(w[d]*wins[d]for d in n),6000),'weight mismatch')
        group[seed]=dict(wins=sum(wins.values()),equal_dimensions_pct=float(100*macro),pooled_pct=100*sum(wins.values())/2100)
    check({k:list(v)for k,v in data.items()}==dict(rgbd=['0','1','2'],rgb=['0'],rsi=['0'],official=['3']),'seed alignment')
    rates=[r['equal_dimensions_pct'] for r in data['rgbd'].values()]
    mean=statistics.mean(rates);sd=statistics.pstdev(rates)
    successes=sum(row['wins']for row in data['rgbd'].values())
    pooled=100*successes/6300
    check([round(k,2)for k in (mean,sd,pooled)]==[52.91,0.35,51.67] and successes==3255,'RGB-D comparison')
    if tex:
        words=' '.join(tex.read_text().split())
        for excerpt in ('6,300 fresh verdicts, 2,100 per seed','We retain every native failure','same task and seed',
            'No development outcome counts','A missing or invalid record cannot trigger substitution',
            '15 reserves for sequence imitation, 15 for making a kong and 25 for tic-tac-toe',
            'Divide the total by 18,000','Neither summary identifies replacement layouts or reports our motion P95',
            f"{data['rgb']['0']['equal_dimensions_pct']:.2f}"+r'\% success with RGB and '+f'{rates[0]:.2f}'+r'\% with RGB-D',
            f'{mean:.2f}'+r'\pm'+f'{sd:.2f}',r'3{,}255/6{,}300\!\approx\!'+f'{pooled:.2f}'+r'\%',
            'PyRUA-RSI reports '+f"{data['rsi']['0']['equal_dimensions_pct']:.2f}"+r'\%'):
            check(excerpt in words,'missing protocol or comparison '+excerpt)
    return dict(planned_per_seed=n,weights=w,reserves_per_seed=sum(int(r['per_seed'])for r in reserves),
                published=data,rgbd=dict(mean_pct=mean,sd_points=sd,successes=successes,pooled_pct=pooled))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--tex',type=Path)
    print(json.dumps(audit(cli.parse_args().tex),indent=2))
