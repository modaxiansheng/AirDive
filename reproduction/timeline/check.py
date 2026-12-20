"""Recompute the retest diagram from the six-decimal times in the development archive."""
import argparse,csv,io,json,hashlib
from decimal import Decimal
from pathlib import Path
D=Path(__file__).resolve().parent
def require(ok,label):
    if not ok:raise ValueError(label)
def calculate(b):
    b=b.replace(b'\r\n',b'\n')
    require(hashlib.sha256(b).hexdigest()=='3783eead7f109f0bbc8397a671a0270735d4b243e5198d6104f1e45a63bb9ddd','retests source')
    data=list(csv.DictReader(io.StringIO(b.decode('ascii'))))
    require(len(data)==18,'complete repair series')
    row,=[r for r in data if r['configuration']=='Mugs randomized' and r['condition']=='revised']
    d,c,f=[int(Decimal(row[k+'_s'])*1_000_000)for k in ('dispatch','change','feedback')]
    end,step=int(row['steps']),int(row['feedback_step'])
    require(0<d<c<5_000_000<f and 1<step<end and row['success']=='0' and int(row['score'])==0,'selected retest')
    return dict(dispatch_us=d,change_us=c,feedback_us=f,to_change_us=c-d,to_feedback_us=f-c,
                first_step=step,total_steps=end,success=False,score=0,
                before_limit_us=5_000_000-c,late_us=f-5_000_000)
def picture(z):
    d,c,f=[z[k+'_us']/1e6 for k in ('dispatch','change','feedback')]
    marks=[f'{112+62*t:.3f}' for t in (d,c,f)]
    # Braces and placeholders in TikZ are easier to distinguish in a literal.
    template=r'''\node[head] at (0,39){(c) When does motion begin?};
\node[anchor=west,text=black!75] at (144,39){Mug hanging $\cdot$ randomized layout $\cdot$ separate retest};
\draw[gridtone] (336,33) -- (336,46);
\node[anchor=east] at (477,39){Native verdict \enspace \textbf{\textcolor{rust}{Fail}} \enspace $\cdot$ \enspace @n@ steps};
\fill[black!5,rounded corners=2] (0,-11) rectangle (94,30);
\node[tit] at (4,24){Before timing};
\node[anchor=west] at (4,14){Warm up the model};
\node[anchor=west] at (4,4){Reset and observe};
\node[anchor=west] at (4,-6){Load task code};
% Only the event timeline is to scale, at 62 pt per second.
\fill[black!10] (112,4.5) rectangle (@x0@,14.5);
\fill[indigo!11] (@x0@,4.5) rectangle (@x1@,14.5);
\fill[rust!27] (@x1@,4.5) rectangle (@x2@,14.5);
\draw[black!70] (112,3) -- (112,17);
\draw[black!80,densely dashed] (422,1) -- (422,29);
\draw[indigo] (@x0@,10) -- (@x0@,17);
\draw[black!80] (@x1@,10) -- (@x1@,17);
\draw[rust] (@x2@,9) -- (@x2@,0);
\draw[edge] (@x2@,9.5) -- (477,9.5);
\fill[indigo] (@x0@,9.5) circle(2.35pt);
\fill[black!85] (@x1@,9.5) circle(2.35pt);
\fill[rust] (@x2@,9.5) circle(2.35pt);
\node[anchor=west,text=indigo] at (140,23){Dispatch @t0@ s $\cdot$ hold};
\node[anchor=east] at (417,23){Target change @t1@ s};
\node[anchor=west] at (425,23){5 s limit};
\node[text=indigo!65!black] at (281,9.5){@gap@ s until the first target change};
\node[anchor=west] at (101,-5){0 s, session starts};
\node[anchor=east,text=rust] at (477,-5){First motion on step @step@ \enspace $\cdot$ \enspace Feedback @t2@ s};'''
    for i,(t,x) in enumerate(zip((d,c,f),marks)):
        template=template.replace(f'@t{i}@',f'{t:.3f}').replace(f'@x{i}@',x)
    return template.replace('@gap@',f"{z['to_change_us']/1e6:.3f}").replace('@n@',str(z['total_steps'])).replace('@step@',str(z['first_step']))
def verify(s,z):
    fig=s.split('% BEGIN METHOD',1)[1].split('% END METHOD',1)[0]
    require(picture(z)in fig,'Figure 3c, labels, geometry and verdict')
    flat=' '.join(s.split())
    for expected in ('same coordinate','before five seconds',f"{z['to_feedback_us']/1000:.0f}~ms after the first target change",
                     f"failed after {z['total_steps']} steps",f"target changed {z['before_limit_us']/1000:.0f}~ms before the deadline. Feedback arrived {z['late_us']/1000:.0f}~ms late"):
        require(expected in flat,'prose '+expected)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--tex',type=Path)
    args=cli.parse_args()
    z=calculate((D.parent/'AirDive-reproduction/revisions.csv').read_bytes())
    if args.tex:verify(args.tex.read_text(),z)
    print(json.dumps(z,indent=2))
