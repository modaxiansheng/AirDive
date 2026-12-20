"""Anonymous, offline recomputation of the two development panels. Python 3.9+."""
import argparse, collections, csv, hashlib, json, re, statistics, sys
from fractions import Fraction as F
from pathlib import Path
DATA = "c7d044682bb082ff58f26aba2e26f23d45ce6268ab02cd3a3c5b8aaa891e3af7"
DIMS = {"Generalization":24, "Precision":8, "Long-Horizon":8, "Memory":6, "Open":8}
STRATA = {"task":7, "wrist":2, "other":45}
ARMS = ("original", "revision")
EVENTS = ("dispatch", "change", "feedback")
LABELS = ("success", "timely", "both")
U = 1000000
H = 5*U

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def validate(rows):
    check(len(rows)==54, "Incomplete panel")
    for field, counts in (("dimension",DIMS),("source",STRATA)):
        check(collections.Counter(r[field] for r in rows)==counts, field)
    check(collections.Counter(r["reset_rgb"] for r in rows)=={"unknown":53,"different":1}, "Image status")
    for r in rows:
        check(r["grippers_equal"]=="1", "Reset opening")
        for a in ARMS:
            check(r[a+"_success"] in ("0","1"), "Binary verdict")
            times=[time(r,a,k) for k in EVENTS]
            check(times[0] is not None and all(x is None or x>=0 for x in times), "Time range")
            v=[float("inf") if x is None else x for x in times]
            check(v==sorted(v), "Time order")
    return rows

def read():
    raw=Path(__file__).with_name("matched.csv").read_bytes().replace(b"\r\n",b"\n")
    check(hashlib.sha256(raw).hexdigest()==DATA, "Corrupted matched data")
    return validate(list(csv.DictReader(raw.decode("ascii").splitlines())))

def time(r,a,k="feedback"):
    x=r[a+"_"+k+"_us"]
    return int(x) if x else None

def flags(r,a):
    s=r[a+"_success"]=="1"
    f=time(r,a)
    early=f is not None and f<H
    return s,early,s and early

def p95(xs):
    values=sorted(xs)
    if not values:
        return None
    k,t=divmod(95*(len(values)-1),100)
    return (values[k]*(100-t)+values[min(k+1,len(values)-1)]*t)/(100*U)

def counts(rows):
    return [[sum(v) for v in zip(*(flags(r,a) for r in rows))] for a in ARMS]

def transitions(rows):
    outcomes=[(flags(r,ARMS[0]),flags(r,ARMS[1])) for r in rows]
    def f(j):
        tab=collections.Counter((x[j],y[j])for x,y in outcomes)
        return [tab[True,True],tab[False,True],tab[True,False],tab[False,False]]
    return [f(i) for i in range(3)]

def stats(rows):
    dims={k:counts([r for r in rows if r["dimension"]==k])for k in DIMS}
    groups={k:transitions([r for r in rows if r["source"]==k])for k in STRATA}
    macro=[[sum(F(dims[d][a][j],n*5) for d,n in DIMS.items()) for j in range(3)] for a in range(2)]
    times={}
    for a in ARMS:
        times[a]={}
        for k in EVENTS:
            t=[time(r,a,k)for r in rows if time(r,a,k) is not None]
            times[a][k]=dict(n=len(t),before_five=sum(x<H for x in t),median_s=statistics.median(t)/U,p95_s=p95(t))
    common=[(time(r,ARMS[0]),time(r,ARMS[1]))for r in rows if all(time(r,a)is not None for a in ARMS)]
    eligibility=[x[0]>F(3,5) and times[a]['feedback']['before_five']>=52 and
                 times[a]['feedback']['p95_s']<5 for a,x in zip(ARMS,macro)]
    return dict(panels=ARMS,columns=LABELS,counts=counts(rows),dimension_counts=dims,
        weighted_fractions=[[str(x)for x in row]for row in macro],
        weighted_percent=[[round(100*float(x),2)for x in row]for row in macro],
        transition_order=["both_panels","revision_only","original_only","neither"],
        transitions=transitions(rows),source_transitions=groups,event_times=times,
        common_feedback=dict(n=len(common),p95_s=[p95(v)for v in zip(*common)],
                             median_difference_ms=statistics.median(y-x for x,y in common)/1000),
        reset_rgb=dict(collections.Counter(r['reset_rgb'] for r in rows)),same_openings=sum(r["grippers_equal"]=="1"for r in rows),
        meets_all_development_criteria=eligibility)

def illustration(rows):
    # Four distinct late-to-timely transitions, identified by released Table 3 times.
    gained=[r for r in rows if not flags(r,ARMS[0])[1] and flags(r,ARMS[1])[1]]
    lookup={"6.056":"Mugs, standard","5.785":"Mugs, random","5.304":"Sweep blocks","---":"Conveyor pick"}
    check(len(gained)==len(lookup), "Unexpected timely gains")
    by_time={display(time(r,ARMS[0])):r for r in gained}
    check(set(by_time)==set(lookup), "Unrecognized original event")
    return [(title,a,[time(by_time[key],a,k) for k in EVENTS],flags(by_time[key],a)[0])
            for key,title in lookup.items()for a in ARMS]

def display(v):
    return "---" if v is None else f"{v/U:.3f}"

def tables(s):
    rows=[]
    for d,pair in list(s["dimension_counts"].items())+[("Total",s["counts"])]:
        title="Long horizon" if d=="Long-Horizon" else d
        rows.append([title,str(DIMS.get(d,54))]+[f"${a}\\to {b}$" for a,b in zip(*pair)])
    extra=[]
    for k,title in zip(["task","wrist","other","all"],["Edited program","Wrist check","Other","All"]):
        v=s["transitions"] if k=="all" else s["source_transitions"][k]
        extra.append([title,str(STRATA.get(k,54))]+[str(x)for block in v for x in block])
    return rows,extra

def verify(tex,rows,s):
    for marker,lines in zip(("dims","changes"),tables(s)):
        block=tex.split(r"\label{tab:"+marker+"}",1)[1].split(r"\bottomrule",1)[0]
        for cells in lines:
            check(" & ".join(cells)+r"\\" in block,"Table mismatch: "+cells[0])
    fig=tex.split("% BEGIN CHANGES\n",1)[1].split("% END CHANGES",1)[0]
    for i,(task,arm,ts,success) in enumerate(illustration(rows)):
        part=fig.split("% record "+str(i)+"\n",1)[1].split("% end row",1)[0]
        check(("{"+task+"}") in part if i%2==0 else True,"Task")
        y=139-(i//2)*39-(i%2)*15
        for x,label in zip([104,344,388,431,468],["AB"[i%2],*map(display,ts),"Pass" if success else "Fail"]):
            check(f"at ({x},{y}){{{label}}}" in part,"Timeline value")
        for j,t in enumerate(ts):
            if t is not None:
                check(f"({126+29*t/U:.4f},{y})" in part,"Timeline event position")
    text=" ".join(tex.split())
    for z in s["event_times"].values():
        check(f"{z['feedback']['p95_s']:.3f}~s" in text, "Observed P95")
    for value in s["weighted_percent"]:
        for idx in [0,2]:
            check(f"{value[idx]:.2f}"+r"\%" in text, "Macro rate")
    common=s["common_feedback"]
    check(f"{common['p95_s'][1]:.3f}~s" in text and
          f"{abs(common['median_difference_ms']):.1f}$~ms" in text, "Common feedback subset")
    return "Matched Table 2, Table 11, Figure 8 and selected prose."

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tex",type=Path)
    p.add_argument("--csv",choices=["dimensions","transitions","timeline"])
    args=p.parse_args()
    rows=read()
    s=stats(rows)
    check(s['counts']==[[31,48,28],[32,52,30]] and s['weighted_fractions']==
          [["19/30","107/120","17/30"],["71/120","113/120","8/15"]],"Counts")
    check(s["meets_all_development_criteria"]==[False,False],"Thresholds")
    if args.tex:
        s["source"]=verify(args.tex.read_text(encoding="utf8"),rows,s)
    if not args.csv:
        print(json.dumps(s,indent=2,allow_nan=False))
        return
    out=csv.writer(sys.stdout,lineterminator="\n")
    if args.csv=="timeline":
        out.writerow(["input","program","dispatch_us","change_us","feedback_us","success"])
        out.writerows((task,arm,*ts,int(ok))for task,arm,ts,ok in illustration(rows))
    elif args.csv=="dimensions":
        out.writerow(["dimension","n"]+[a+"_"+k for a in ARMS for k in LABELS])
        for k,v in list(s["dimension_counts"].items())+[("Total",s["counts"])]:
            out.writerow([k,DIMS.get(k,54),*v[0],*v[1]])
    else:
        out.writerow(["source","n"]+[k+"_"+x for k in LABELS for x in s["transition_order"]])
        out.writerows(tables(s)[1])

if __name__=="__main__":
    main()
