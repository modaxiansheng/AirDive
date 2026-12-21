"""Draw Figure 1 from the paper's CSV extracts and paired action records.

Run from the project root with matplotlib installed:
    python3 scripts/first_figure.py figure1.png
The default input is docs/paper/AirDive-TR-sources.zip. To use its extracted
contents instead, append --source <directory>. Files are read locally.
"""
import argparse
import csv
import io
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def outcomes(read):
    def rows(name):
        return list(csv.DictReader(io.StringIO(read(name).decode('utf-8'))))

    rosters = []
    for key, ref in [('base', 'original'), ('pro', 'original'), ('plus', 'q4')]:
        records = rows('rosters/' + key + '.csv')
        delta = Counter()
        gains = losses = 0
        for r in records:
            diff = int(r['joint']) - int(r[ref])
            delta[r['suite'], int(r['task'][1:])] += diff
            gains += diff == 1
            losses += diff == -1
        if key != 'plus':
            assert not any(int(r['joint']) != int(r[ref]) for r in records if r['suite'] == 'Spatial')
        assert len(delta) == 40 and sum(delta.values()) == gains - losses
        rosters.append((len(records), sum(int(r['joint']) for r in records), gains, losses, delta))
    assert [x[:4] for x in rosters] == [(2000, 1905, 65, 3), (8000, 6483, 404, 3), (280, 164, 2, 65)]
    caps = [[int(r[k]) for k in ('scheduled', 'wins', 'unresolved')]
            for r in rows('incomplete/outcomes.csv')]
    assert len(caps) == 5 and list(map(sum, zip(*caps))) == [6300, 3844, 118]
    tasks = rows('k9tasks/tasks.csv')
    goal, = [r for r in tasks if r['suite'] == 'Goal' and r['task'] == '3']
    embo = rows('embo/match.csv')
    ext = []
    # Published counts from the EmboDive catalog as documented in embo/check.py.
    for base, published in [(True, 58), (False, 108)]:
        part = [r for r in embo if r['side'] == 'Joint' and (r['axis'] == 'Base') == base]
        ext.append((sum(int(r['joint']) for r in part), published, len(part)))
    for part in ([goal], tasks):
        ext.append(tuple(sum(int(r[key]) for r in part) for key in ('airdive', 'k9d', 'starts')))
    assert ext == [(73, 58, 80), (127, 108, 160), (176, 165, 200), (6483, 7511, 8000)]
    return rosters, caps, ext


def drawer_outcomes(read):
    """Recover both policies from the drawer records used in information/check.py."""
    def rows(path):
        return list(csv.DictReader(io.StringIO(read(path + '.csv').decode('utf-8'))))

    source = rows('overlap/pairs')
    pairs, missing = [], []
    for j, panel in enumerate(('pairedview', 'matcheddepth', 'rim', 'heldout'), 2):
        raw = rows(panel + '/trials')
        index = rows(panel + '/inputs') if panel == 'heldout' else [r for r in raw if r['mode'] == 'A']
        field = 'error_mm' if panel == 'heldout' else 'best_mm'
        for t in source:
            if int(t['study']) != j or t['first_n'] != '1' or float(t['original_mm']) <= 12:
                continue
            if t['condition'] not in (('full', 'local') if j == 2 else ('off', 'band')):
                continue
            x, = [r for r in index if r['condition'] == t['condition'] and r[field] == t['original_mm']]
            cell = [r for r in raw if (r['layout'], r['condition']) == (x['layout'], x['condition'])]
            if not any(r['sequence'] == 'add' for r in cell):
                missing.append((panel, x['layout'], x['condition']))
                continue
            a, = [r for r in cell if r['mode'] == 'A']
            ref, = {int(r['success']) for r in cell if r['sequence'] == 'refit'}
            d, = {(int(r['success']), int(r['stable'])) for r in cell if r['sequence'] == 'add'}
            actual = (int(a['success']), int(a['stable']))
            call = int(a['sequence'] == 'refit+add')
            assert call == 1 - ref and d[0] == actual[0] == 1
            pairs.append((t['first_image'], ref, call, d, actual))
    assert missing == [('heldout', '10', 'band')]
    sizes = Counter(row[0] for row in pairs)
    forced = [r[0] for r in pairs if r[2]]
    assert len(pairs) == 105 and len(sizes) == 53
    assert len(forced) == len(set(forced)) == 20 and all(sizes[f] == 2 for f in forced)
    stable = tuple(sum(r[k][1] for r in pairs) for k in (3, 4))
    assert stable == (91, 92)
    return len(pairs), len(forced), stable


def basket_outcomes(read):
    """Recombine the measured N/D branches using the published L and J ranks."""
    from fractions import Fraction as F
    tasks = (46, 47, 48, 49, 50, 51, 54)
    layouts = (5, 6, 7, 8)
    keys = [(t, i) for t in tasks for i in layouts]
    def rows(name):
        return csv.DictReader(io.StringIO(read('information/'+name+'.csv').decode('utf-8-sig')))
    def key(r):
        return int(r['task']), int(r['layout'])
    pairs = {k: {} for k in keys}
    regions = {k: [] for k in keys}
    for r in rows('transfer'):
        k = key(r)
        if k in pairs:
            assert r['arm'] not in pairs[k]
            pairs[k][r['arm']] = r
    for r in rows('pooled'):
        if key(r) in regions:
            regions[key(r)].append(r)
    base, delta, low, joint = 0, {}, {}, {}
    for k in keys:
        a,b = (pairs[k][arm] for arm in 'ND')
        assert all(a[s] == b[s] for s in ('start_sha256','camera_sha256','preview_sha256','prefix_sha256'))
        assert a['extra']=='0' and b['extra']=='1' and b['end_native']=='1'
        base += int(a['end_native'])
        delta[k] = int(b['end_native'])-int(a['end_native'])
        empty = not int(a['candidates'])
        ratio = F(int(a['top_points']),int(a['points'])) if not empty else F(0)
        dup = int(a['duplicate'])
        tier = 0 if empty else 1 if dup or int(a['unstable']) else 3 if int(a['blocked']) else 2
        conflict = False
        if dup and k[0] in (46,50):
            assert len(regions[k]) == int(a['candidates'])
            assert all(r['preview_sha256']==a['preview_sha256'] for r in regions[k])
            pick = min(regions[k],key=lambda r: sum((F(r['pick_'+x])-F(r[x]))**2 for x in ('x_mm','y_mm')))
            contrast = max(regions[k],key=lambda r:F(r['red'])-F(r['blue']))
            conflict = pick != contrast
        tie = int(a['tie']),k[0]
        low[k] = not empty,ratio,tie
        joint[k] = not empty,not conflict,tier,-ratio,tie
    budget = len(keys)//2
    reserved = base + sum(sum(sorted((delta[t,i] for i in layouts),reverse=True)[:2]) for t in tasks)
    pooled = [base+sum(delta[k] for k in sorted(keys,key=rank.get)[:budget]) for rank in (joint,low)]
    assert (base,budget,reserved,pooled)==(15,14,22,[28,28])
    return tasks,layouts,base,delta,budget,[reserved]+pooled


def draw(read, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    matplotlib.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','DejaVu Sans']})
    outcomes(read)
    n,q,(direct,selective) = drawer_outcomes(read)
    m = n-q
    tasks,layouts,base,delta,budget,totals = basket_outcomes(read)
    w,h = 2888,1366
    fig = plt.figure(figsize=(w/72,h/72),dpi=72,facecolor='white')
    ax = fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0))
    ax.set_axis_off()
    navy,red,blue = '#181C62','#D71440','#0054A6'
    grey,pale,guide = '#49586A','#E6EBF2','#BEC9D9'
    labels=[]
    def txt(x,y,s,size=46,c=navy,b=False,a='left',limit=None):
        t=ax.text(x,y,str(s),fontsize=size,color=c,ha=a,va='center',
                  weight='bold' if b else 'normal',zorder=10)
        if limit:
            width=t.get_window_extent(renderer).width
            if width>limit: t.set_fontsize(size*limit/width)
        labels.append(t)
        return t
    renderer=fig.canvas.get_renderer()
    def mid(x,y,s,size=46,c=navy,b=False,limit=None):
        return txt(x,y,s,size,c,b,'center',limit)
    def line(x,y,u,v,c=guide,lw=3,ls='-'):
        ax.plot([x,u],[y,v],color=c,lw=lw,solid_capstyle='butt',linestyle=ls,zorder=4)
    def rect(x,y,w,h,c):
        ax.add_patch(Rectangle((x,y),w,h,fc=c,ec='none',zorder=2))
    def heading(x,y,letter,s,subtitle):
        txt(x,y,letter,62,red,True)
        txt(x+72,y,s,60,navy,True,limit=903)
        txt(x,y+82,subtitle,46,grey,limit=965)
    # Drawer study. Both estimates of placement retention are measured.
    heading(12,46,'a','105 drawer inputs','Matched inputs with controlled depth loss')
    mid(483,219,'Extra views',45,grey,True)
    mid(701,219,'Native',45,grey,True)
    mid(902,195,'After',43,grey,True)
    mid(902,243,'withdrawal',43,grey,True,205)
    line(12,283,1007,283)
    for j,(method,views,passed,held,c) in enumerate([
            ('Refit only',0,m,76,grey),('Always look',n,n,direct,blue),('AirDive',q,n,selective,red)]):
        y=350+j*119
        txt(12,y,method,49,c,True,limit=276)
        rect(325,y-18,188,36,pale)
        rect(325,y-18,188*views/n,36,c)
        mid(576,y,views,52,c,True)
        mid(701,y,passed,52,c,True)
        mid(902,y,held,52,c,True)
    heading(12,735,'b','Information and budget','Maximum expected native successes')
    def X(v): return 107+v*13.8
    def Y(s): return 1262-(s-m)*17.15
    for v in (85,95,105):
        txt(88,Y(v),v,44,grey,False,'right')
        line(X(0),Y(v),X(40),Y(v),pale,3)
    for v in (0,10,20,30,40):
        mid(X(v),1321,v,44,red if v==q else grey,v==q)
    line(X(q),Y(n)-18,X(q),Y(m)+10,grey,3,(0,(5,5)))
    for j,(title,slope,c,marker) in enumerate([
            ('Refit list size',1,red,'o'),('First image',.5,blue,'s'),('Uniform',q/n,grey,'^')]):
        stop=min(40,q/slope)
        value=m+q*slope
        line(X(0),Y(m),X(stop),Y(m+stop*slope),c,10)
        if stop<40: line(X(stop),Y(n),X(40),Y(n),c,10)
        ax.plot(X(q),Y(value),marker=marker,ms=29,mec='white',mew=4,mfc=c,zorder=6)
        y=961+119*j
        ax.plot(719,y,marker=marker,ms=25,mec=c,mfc=c)
        txt(751,y,title,44,c,True,limit=258)
        txt(751,y+51,'%.2f'%value if j==2 else '%d'%value,49,c,True)
    txt(705,1321,'Extra views (Q)',44,grey,limit=308)
    txt(701,883,'At Q = 20',44,navy,True)
    # Central scene and detail are one and the same measured front image.
    frame=plt.imread(io.BytesIO(read('information/basket.png')),format='png')
    assert frame.shape[:2]==(384,384) and delta[46,5]==1
    cx=1445
    left,right=1061,1829
    logo=mid(cx,89,'AirDive',147,navy,True)
    box=logo.get_window_extent(renderer)
    logo.set_visible(False)
    labels.pop()
    txt(box.x0-1,89,'Air',147,navy,True)
    txt(box.x1+1,89,'Dive',147,red,True,'right')
    mid(cx,204,'Basket task 46, layout 5',48,navy,True,758)
    y0=258
    ax.imshow(frame,extent=(left,right,y0+768,y0),interpolation='lanczos')
    # Pixel bounds around the two observed cans, with a 1.5x detail.
    x0,x1,v0,v1=17,149,230,335
    u=left+2*x0; v=y0+2*v0
    end=left+2*x1; foot=y0+2*v1
    for x,y,s,t in [(u,v,1,1),(u,foot,1,-1),(end,v,-1,1),(end,foot,-1,-1)]:
        line(x,y,x+42*s,y,'white',6)
        line(x,y,x,y+t*42,'white',6)
    zoom=2.81
    zx,zy=left,1052
    zw,zh=(x1-x0)*zoom,(v1-v0)*zoom
    ax.imshow(frame[v0:v1,x0:x1],extent=(zx,zx+zw,zy+zh,zy),interpolation='lanczos')
    for x,xx in ((u,zx),(end,zx+zw)):
        line(x,foot,xx,zy,'white',7)
        line(x,foot,xx,zy,guide,3)
    mid(1641,1101,'Two candidates',46,navy,True,364)
    line(1460,1151,1829,1151)
    for j,(name,score,c) in enumerate([('Front','Fail',grey),('Overhead','Pass',red)]):
        y=1208+j*98
        txt(1460,y,name,45,grey,limit=208)
        txt(1827,y,score,49,c,True,'right')
    # Basket study, kept separate from the controlled drawer experiment.
    right0=1889
    heading(right0,46,'c','28 basket inputs','Unmodified depth across seven tasks')
    txt(right0,218,'Task',44,grey,True)
    for col,t in enumerate(tasks):
        mid(2131+115*col,218,t,46,navy,True)
    for row,i in enumerate(layouts):
        y=307+78*row
        txt(right0,y,'Layout '+str(i),44,grey,limit=172)
        for col,t in enumerate(tasks):
            gain=delta[t,i]
            x=2131+115*col
            rect(x-53,y-35,106,70,red if gain else '#E4EEF8')
            mid(x,y-1,'+' if gain else '=',56,'white' if gain else blue,True)
    for x,mark,name,c in [(1910,'+','View helps (13)',red),(2437,'=','Both pass (15)',blue)]:
        mid(x,621,mark,56,c,True)
        txt(x+43,621,name,45,c,True,limit=392)
    heading(right0,735,'d',f'Pooling the same {budget} views','Offline selection from paired executions')
    for j,(label,total) in enumerate(zip(('2/task ceiling','Pooled J','Pooled L'),totals)):
        y=943+j*129
        txt(right0,y,label,47,navy,True,limit=297)
        for k in range(28):
            c=blue if k<base else red if k<total else pale
            rect(2204+k*18.1,y-35,15.5,70,c)
        txt(2876,y,f'{total}/28',53,red if j else navy,True,'right')
    for x,c,key in [(1889,blue,'Both pass'),(2231,red,'View helps'),(2590,pale,'Unsolved')]:
        rect(x,1299,42,42,c)
        txt(x+54,1320,key,43,grey,limit=233)
    fig.canvas.draw()
    boxes=[(s.get_window_extent(fig.canvas.get_renderer()),s.get_text()) for s in labels]
    for j,(box,label) in enumerate(boxes):
        assert box.x0>=0 and box.x1<=w and box.y0>=0 and box.y1<=h, (label,box)
        for b,t in boxes[:j]:
            assert not box.overlaps(b), (t,label)
    fig.savefig(output,dpi=72,metadata={'Software':'AirDive'})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source', type=Path, default=ROOT / 'docs/paper/AirDive-TR-sources.zip')
    args = parser.parse_args()
    if args.source.is_dir():
        draw(lambda name: (args.source / name).read_bytes(), args.output)
    else:
        with ZipFile(args.source) as archive:
            draw(archive.read, args.output)
