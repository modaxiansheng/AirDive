"""Recompute the two clock boundaries and check the retest timeline offline."""
import argparse, csv, hashlib, json, statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent

def require(ok,label):
    if not ok:raise ValueError(label)

def rows(path,digest):
    b=path.read_bytes().replace(b"\r\n",b"\n")
    require(hashlib.sha256(b).hexdigest()==digest, "Data mismatch in "+path.name)
    return list(csv.DictReader(b.decode('ascii').splitlines()))

def events(rows,prefix):
    responses=[int(x[prefix+'_feedback_us']) if x[prefix+'_feedback_us'] else None for x in rows]
    return [sum(t is not None and t<5000000 for t in responses),
            sum(t is not None and t>=5000000 for t in responses),responses.count(None)]

def report(tex=None):
    data=rows(HERE/'calls.csv',"e446b00506d291f990cca7dd4dab94dce8a4eea910b06d4ff19d55372b7af60c")
    matched=rows(HERE.parent/'comparison'/'matched.csv',"c7d044682bb082ff58f26aba2e26f23d45ce6268ab02cd3a3c5b8aaa891e3af7")
    retests=rows(HERE.parent/'AirDive-reproduction'/'revisions.csv',"3783eead7f109f0bbc8397a671a0270735d4b243e5198d6104f1e45a63bb9ddd")
    require(len(data)==len(matched)==54,'panel length')
    summary={}
    for p,k in [('a','original'),('b','revision')]:
        calls=[int(x[p+'_control_us'])for x in data]
        setup=[int(x[p+'_setup_us'])for x in data]
        for c,s,r in zip(calls,setup,matched):
            require(0<s and 0<int(r[k+'_feedback_us'] or r[k+'_dispatch_us'])<=c,'event outside control call')
        summary[p]=dict(setup_median_s=statistics.median(setup)/1e6,call_median_s=statistics.median(calls)/1e6,
            summed_calls_s=sum(calls)/1e6,early_late_missing=events(matched,k))
    a,b=summary['a'],summary['b']
    require(a['early_late_missing']==[48,5,1] and b['early_late_missing']==[52,2,0],'event counts')
    first=[v['b_first_channel']for v in data]
    rev=[v for v in data if int(v['b_gripper_reversal'])]
    require(len(rev)==2 and all(v['b_first_channel']=='gripper'for v in rev),'grip reversals')
    require((first.count('arm'),first.count('gripper'))==(44,10),'first channel')
    b.update(arm=first.count('arm'),gripper_only=first.count('gripper'),gripper_reversals=len(rev))
    trial,=[r for r in retests if r['configuration']=='Mugs randomized' and r['condition']=='revised']
    times=[float(trial[k+'_s']) for k in ('dispatch','change','feedback')]
    d,c,f=times
    require(trial['success']=='0' and d<c<5<f,'separate retest')
    summary['separate_retest']=dict(dispatch_s=d,change_s=c,feedback_s=f,success=False,
             change_before_limit_ms=round(1000*(5-c)),feedback_after_limit_ms=round(1000*(f-5)))
    if tex:
        s=tex.read_text(encoding='utf8')
        fig=s.split('% BEGIN METHOD',1)[1].split('% END METHOD',1)[0]
        for t,name in zip(times,['Dispatch','Target change','Feedback']):
            require(f'({112+62*t:.3f},9.5) circle(2.35pt)'in fig and f'{name} {t:.3f} s'in fig,'timeline '+name)
        require('(422,1) -- (422,29)'in fig and 'session starts'in fig,'timeline limits')
        s=' '.join(s.split())
        for text in (f"Median setup took {a['setup_median_s']:.2f}~s in A and {b['setup_median_s']:.2f}~s in B",
             f"of {a['call_median_s']:.2f}~s and {b['call_median_s']:.2f}~s, respectively",
             f"this took {a['summed_calls_s']:,.1f}~s in A and {b['summed_calls_s']:,.1f}~s in B",
             "Five responses came late and one episode had no qualifying motion. All 54 responded in the first revision, 52 on time.",
             "44 first responses involved an arm and 10 only a gripper. Two of the latter",
             f"target changed {round(1000*(5-c))}~ms before the deadline. Feedback arrived {round(1000*(f-5))}~ms late"):
            require(text in s,'text mismatch for '+text)
        summary['verified']='Warm deadlines, full calls, first response channel counts and Figure 3c'
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tex',type=Path)
    print(json.dumps(report(parser.parse_args().tex),indent=2))
