"""Regenerate Figures 1 and 2 from recorded data without running archive code.

Install NumPy and Matplotlib, then run from the project root:
    python3 scripts/first_figure.py figure1.png --pipeline figure2.png

The default input is docs/paper/AirDive-TR-sources.zip. Pass --source with
an alternate report archive or an unpacked report directory to use it instead.
The separate drawer, basket and benchmark checks remain available below.
"""
import argparse
import csv
import io
import subprocess
import sys
import tempfile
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


def draw(read, output, pipeline=None):
    """Pass only the required CSVs and frames to the local rendering scripts."""
    if not __debug__:
        raise SystemExit('Enable assertions for data checks.')
    if pipeline is not None and Path(output).resolve() == Path(pipeline).resolve():
        raise ValueError('Use different output files for the two figures.')
    inputs = ['crossover.csv', 'cloud0.csv']
    plots = [('first.py', output)]
    if pipeline is not None:
        inputs.extend(['initial.png', 'look.png', 'motion.csv'])
        plots.append(('pipeline.py', pipeline))
    with tempfile.TemporaryDirectory() as temp:
        for name in inputs:
            (Path(temp) / name).write_bytes(read('information/' + name))
        for script, target in plots:
            program = Path(__file__).with_name('figures') / script
            subprocess.run([sys.executable, '-B', program, target, temp], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pipeline', type=Path, help='Also render Figure 2 to this file')
    parser.add_argument('--source', type=Path, default=ROOT / 'docs/paper/AirDive-TR-sources.zip')
    args = parser.parse_args()
    if args.source.is_dir():
        draw(lambda name: (args.source / name).read_bytes(), args.output, args.pipeline)
    else:
        with ZipFile(args.source) as archive:
            draw(archive.read, args.output, args.pipeline)
