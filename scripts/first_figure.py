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


def draw(read, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rosters, caps, ext = outcomes(read)
    w, h = 2888, 1366
    fig = plt.figure(figsize=(w / 72, h / 72), dpi=72, facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    ink, muted, rule = '#102d40', '#42586b', '#dbe4eb'
    green, rust, blue = '#00746c', '#b4461d', '#405e9a'
    font = 'DejaVu Sans'
    texts = []

    def text(x, y, label, size=40, color=ink, bold=False, align='left', limit=690):
        artist = ax.text(x, y, label, fontsize=size, fontfamily=font, color=color,
                         va='center', ha=align, weight='bold' if bold else 'normal')
        texts.append((artist, limit))

    def rect(x, y, width, height, color):
        ax.add_patch(Rectangle((x, y), width, height, linewidth=0, color=color))

    from matplotlib.patches import FancyBboxPatch
    n, q, (ds, a_s) = drawer_outcomes(read)
    m = n - q
    def pill(x, y, width, height, color):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle="round,pad=0,rounding_size=16", fc=color, ec='none'))
    def label(x,y,s,size=46,c=ink,b=True):
        text(x,y,s,size,c,b,limit=2850)
    def mid(x,y,s,size=44,c=ink,b=False):
        text(x,y,s,size,c,b,'center',1040)
    teal, pale, amber = '#e0f2ee','#ebf0f6','#fff0e6'
    label(14,51,'a    Which inputs need another view?',57)
    label(14,132,'105 matched inputs with controlled depth loss',44,muted,False)
    label(1510,51,'b    What can each policy see?',57)
    label(1510,132,'Expected successes at a given view budget',44,muted,False)
    rect(1440,10,3,664,rule)
    for idx, (key, v, a, stable, c) in enumerate([
        ('Refit only',0,m,76,muted),('Always look',n,n,ds,blue),('AirDive',q,n,a_s,green)]):
        y=342+idx*130
        if idx==2:
            pill(6,y-58,1394,116,teal)
        label(32,y,key,47,c)
        rect(475,y-17,336,34,'#d5e1e7')
        if v:
            rect(475,y-17,336*v/n,34,c)
        mid(886,y,str(v),49,c,True)
        mid(1086,y,str(a),49,c,True)
        mid(1301,y,str(stable),49,c,True)
    for x,s in [(695,'Extra views'),(1086,'Native'),(1301,'Stable')]:
        mid(x,235,s,44,ink,True)
    rect(10,278,1388,3,rule)
    chart = fig.add_axes([1634/w, (h-588)/h, 904/w, 366/h])
    for side in ('top','right','bottom','left'):
        chart.spines[side].set_visible(False)
    chart.set_axisbelow(True)
    chart.grid(axis='y',linewidth=3,color=rule)
    chart.set(xlim=(0,50), ylim=(84,106), xticks=[0,q,2*q], yticks=[85,95,105])
    chart.tick_params(length=0,labelsize=42,pad=12,colors=muted)
    chart.plot([q,q],[84,105],color=muted,linestyle=(0,(4,5)),lw=3)
    for group, slope, color, y in [('List size',1,green,105),('First image',.5,blue,99),('Uniform',q/n,muted,94)]:
        stop=min(50,q/slope)
        chart.plot([0,stop,50],[m,m+stop*slope,m+stop*slope],color=color,lw=10,solid_capstyle='round')
        chart.plot(q,m+q*slope,'o',ms=23,mec='white',mew=3,mfc=color,clip_on=False)
        chart.text(51,y,group,fontsize=43,ha='left',va='center',color=color,weight='bold')
    chart.annotate('95',(q,95),xytext=(22,-52),textcoords='offset points',fontsize=42,color=blue,weight='bold')
    mid(2680,625,'Extra views',40,muted)
    rect(10,706,w-20,4,ink)
    label(14,776,'c    Both policies spend two views. Moving one view corrects a wrong lift.',55)
    data = list(csv.DictReader(io.StringIO(read('heldout/inputs.csv').decode())))
    runs = list(csv.DictReader(io.StringIO(read('heldout/trials.csv').decode())))
    cols = [r for r in data if int(r['A_views'])+int(r['V460_views'])]
    assert [(r['layout'],r['condition']) for r in cols]==[(str(k),'band') for k in (3,5,10)]
    for x,s in [(14,'Held-out layouts'),(2200,'Solved pairs'),(2560,'Stable pairs')]:
        label(x,900,s,43)
    for j,r in enumerate(cols):
        x=771+j*558
        mid(x,900,'Layout '+r['layout'],45,ink,True)
        mid(x,1290,f"{float(r['shift_mm']):.2f} mm",45,ink,True)
    label(16,1290,'Target spacing',45,ink,True)
    for k,(mode,name,color) in enumerate([('V460','V460',blue),('A','AirDive',green)]):
        y=1028+127*k
        label(16,y,name,51,color)
        outcomes_by_layout={}
        for r in runs:
            if r['mode']==mode and r['condition'] in ('band','off'):
                outcomes_by_layout.setdefault(r['layout'],[]).append(r)
        assert len(outcomes_by_layout)==16 and all(len(pair)==2 for pair in outcomes_by_layout.values())
        for j,field in enumerate(('success','stable')):
            solved=sum(all(int(r[field]) for r in pair) for pair in outcomes_by_layout.values())
            assert solved==10+k-j
            mid(2351+345*j,y,f'{solved}/16',47,color,True)
        for j,r in enumerate(cols):
            x=771+j*558
            call=int(r[mode+'_views'])
            run,=[v for v in outcomes_by_layout[r['layout']] if v['condition']=='band']
            bad=int(run['wrong_lift'])
            msg='wrong bowl' if bad else ('stable' if int(run['stable']) else 'brief lapse')
            pill(x-266,y-53,532,106,amber if bad else (teal if call else pale))
            mid(x,y,('Look' if call else 'Refit')+'  ·  '+msg,42,rust if bad else (green if call else ink),True)
    mid(2512,1290,'Both variants must pass',40,muted)
    fig.canvas.draw()
    for obj, limit in texts:
        box = obj.get_window_extent(fig.canvas.get_renderer())
        assert box.width <= limit and box.xmin >= 0 and box.xmax <= w, (obj.get_text(), box.width, limit)
    fig.savefig(output, dpi=72, metadata={'Software': 'AirDive'})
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
