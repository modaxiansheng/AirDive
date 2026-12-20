"""Reproduce observed-event and all-episode columns from paired development records."""
from pathlib import Path
from collections import Counter
import argparse,csv,hashlib,io,json,statistics
def need(test,name):
    if not test:raise ValueError(name)
def read(root,k,digest):
    b=(root/k).read_bytes().replace(b'\r\n',b'\n')
    need(hashlib.sha256(b).hexdigest()==digest,'input mismatch '+k)
    rows=list(csv.DictReader(io.StringIO(b.decode())))
    need(len(rows)==54,'input count')
    return rows
def slot(time):return 'absent'if time is None else 'early' if time<5_000_000 else 'late'
def measure(root):
    m=read(root,'comparison/matched.csv','c7d044682bb082ff58f26aba2e26f23d45ce6268ab02cd3a3c5b8aaa891e3af7')
    p=read(root,'parallel/results.csv','a55cb097425c185819442d0ec409a0b4b2569abe9d883481078f606969857723')
    need([int(r['row'])for r in p]==list(range(54)),'paired order')
    records={};table=[];complete={}
    for run,data,prefix in [('A',m,'original_'),('B',m,'revision_'),('P',p,'')]:
        results=[int(r[prefix+'success']) for r in data]
        need(set(results)<={0,1},'binary outcomes')
        for event,col in [('Dispatch','dispatch'),('Target change','change'),('Feedback','feedback')]:
            ts=[int(r[prefix+col+'_us']) if r[prefix+col+'_us'] else None for r in data]
            finite=[t for t in ts if t is not None]
            n=len(finite)
            q=statistics.quantiles(finite,n=20,method='inclusive')[-1]
            counts=Counter((slot(t),y)for t,y in zip(ts,results))
            early=counts['early',0]+counts['early',1]
            need(n+counts['absent',0]+counts['absent',1]==54,'denominator')
            if run=='A' or col=='feedback':
                table.append([event+' '+run,n,f'{statistics.median(finite)/1e6:.3f}',f'{q/1e6:.3f}',f'{early}/54',counts['early',1],counts['early',0]])
            if col=='feedback':
                records[run]=list(zip(ts,results))
                complete[run]={k:{'pass':counts[k,1],'fail':counts[k,0]}for k in ('early','late','absent')}
    missing=[i for i,(t,y)in enumerate(records['A'])if t is None]
    need(len(missing)==1,'absent in A')
    trajectory=[records[k][missing[0]]for k in 'ABP']
    need(trajectory==[(None,0),(1893167,0),(1848797,0)],'absence and subsequent early failures')
    timely={k:{i for i,(t,_)in enumerate(z) if slot(t)=='early'}for k,z in records.items()}
    need(timely['A']<timely['B']==timely['P'] and len(timely['P'])==52,'same timely set')
    changes=Counter((records['B'][i][1],records['P'][i][1])for i in timely['P'])
    need(changes[0,1]==5 and changes[1,0]==2,'early changes')
    need(all(records[k][i][1]for k in 'BP' for i in set(range(54))-timely['P']),'late cases')
    need(slot(5_000_000)=='late' and slot(4_999_999)=='early' and slot(None)=='absent','strict cutoff')
    return dict(table=table,feedback=complete,early_in_both=len(timely['B']&timely['P']),
        early_changes=dict(gains=changes[0,1],losses=changes[1,0]),absent_A_then_feedback_us=[a[0]for a in trajectory])
def tab(rows):
    return '\n'.join(('\\midrule\n'if i==2 else '')+' & '.join(map(str,r))+r'\\' for i,r in enumerate(rows))
def verify(text,stats):
    body=text.split(r'\label{tab:panel-response}',1)[1].split(r'\bottomrule',1)[0]
    need(tab(stats['table'])in body,'all rows and denominators')
    flat=' '.join(text.split())
    for phrase in ('Seen counts observed events','Pass and Fail split the early episodes by final outcome',
                   'at 1.893~s in B and 1.849~s in P','failed in all three runs',
                   'same 52 inputs','19 failures','33/54 inputs (61.11'+r'\% pooled)','five failures became successes and two successes became failures'):
        need(phrase in flat,'missing '+phrase)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tex',type=Path)
    args=p.parse_args()
    stats=measure(Path(__file__).resolve().parents[1])
    if args.tex:verify(args.tex.read_text(),stats)
    print(json.dumps(stats,indent=2))
