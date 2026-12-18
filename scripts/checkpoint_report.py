"""Rebuild and verify the dated experiment page from standard-library CSV readers."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from scripts import base_pairs, pro_pairs, verify_dojo_extensions, verify_plus_completion

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'checkpoint'
SITE = ROOT / 'docs' / 'checkpoint-data.js'


def require(value, message):
    if not value:
        raise ValueError(message)


def table(name, root=DATA):
    with (root / (name + '.csv')).open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(rows and all(None not in row and None not in row.values() for row in rows), name)
    key = 'uid' if 'uid' in rows[0] else 'id' if 'id' in rows[0] else None
    if key:
        require(len({x[key] for x in rows}) == len(rows), 'Repeated trial in ' + name)
    return rows


def p95(rows):
    values = sorted(float(x['motion_ms']) for x in rows if x['motion_ms'])
    require(values and all(math.isfinite(x) and x >= 0 for x in values), 'Invalid first-motion clock')
    s = (len(values) - 1) * .95
    k = int(s)
    return round(values[k] + (s - k) * (values[math.ceil(s)] - values[k]), 2)


def verify(rows, n, wins, missing, tail):
    require(len(rows) == n and all(x['success'] in ('0', '1') for x in rows), 'Native outcome missing')
    require(sum(int(x['success']) for x in rows) == wins, 'Success count differs')
    require(sum(not x['motion_ms'] for x in rows) == missing, 'Motion coverage differs')
    require(p95(rows) == tail, 'Latency differs')


def matched(new, old):
    ref = {x['id']: x['success'] for x in old}
    require(all(ref.get(x['uid']) == x['old_success'] for x in new), 'Reference mismatch')
    return tuple(sum((x['old_success'], x['success']) == pair for x in new)
                 for pair in [('0', '1'), ('1', '0')])


def cartons():
    rows = table('carton-diagnostic')
    require(len(rows) == len({(x['scene'], x['arm'], x['episode']) for x in rows}) == 40,
            'Invalid diagnostic trial roster')
    for scene, expected in [('original', (0, 6, 6)), ('swapped', (0, 0, 6))]:
        group = [x for x in rows if x['scene'] == scene]
        require(len(group) == 18, 'Missing scene')
        for arm, wins in zip('ABC', expected):
            trials = [x for x in group if x['arm'] == arm]
            require({int(x['episode']) for x in trials} == {0, 7, 17, 25, 36, 49}, 'Unpaired layout')
            require(sum(int(x['success']) for x in trials) == wins, 'Carton score differs')
            if arm == 'C':
                require(all({x['first_panel'], x['second_panel']} == {'0', '1'} for x in trials),
                        'Inconsistent predictions after swapping crop order')
    control = [x for x in rows if x['scene'] == 'control']
    require(len(control) == 4 and all(x['success'] == '1' for x in control), 'Control differs')
    return [median(float(x['selection_ms']) for x in rows if x['arm'] == k and x['selection_ms'])
            for k in 'BC']


def build():
    base = table('base-pose')
    verify(base, 2000, 1844, 1, 73.36)
    require(matched(base, table('base-2000', DATA.parent)) == (4, 3), 'Base differences')
    require(sum(x['success'] == '1' and bool(x['motion_ms']) and float(x['motion_ms']) <= 100
                for x in base) == 1803, 'Timed successes differ')
    verify(table('base-joint-pilot'), 200, 190, 0, 101.70)
    paired = base_pairs.check_table(table('base-paired', DATA.parent))
    joint_base = base_pairs.stats(paired, 'joint')
    compare = base_pairs.changes(paired, 'original', 'joint')
    require((joint_base['successes'], joint_base['no_motion'], round(joint_base['motion_p95_ms'], 2),
             joint_base['motion_100ms_success'], joint_base['progress_100ms_success'], joint_base['no_progress'],
             joint_base['full_20s_success'], joint_base['charged_20s_success'], compare['gains'], compare['losses'])
            == (1905, 0, 101.83, 1805, 1165, 3, 1904, 1893, 65, 3), 'Joint Base metrics differ')
    pro = table('pro-joint')
    verify(pro, 8000, 6483, 195, 422.46)
    axes = {'lan': 1910, 'object': 1401, 'swap': 1546, 'task': 1626}
    for axis, wins in axes.items():
        s = [x for x in pro if x['axis'] == axis]
        require(len(s) == 2000 and sum(int(x['success']) for x in s) == wins, axis)
    original = [r for axis in axes for r in table('pro-' + axis, DATA.parent)]
    require(matched(pro, original) == (404, 3), 'PRO differences')
    require(sum(not x['progress_ms'] for x in pro) == 413, 'PRO task progress')
    for k, deadline, wins in [('motion_ms', 100, 5592), ('progress_ms', 100, 3372), ('full_s', 20, 6423)]:
        require(sum(x['success'] == '1' and bool(x[k]) and float(x[k]) <= deadline for x in pro)
                == wins, 'Timed success count for ' + k)
    require(sum(x['ranked'] == '1' for x in pro) == 857, 'Model selection')
    panels = table('plus-panels')
    a, b = ([x for x in panels if x['group'] == g] for g in ('dev', 'new'))
    verify(a, 280, 227, 14, 795.72)
    verify(b, 280, 223, 22, 864.30)
    require(len(panels) == 560 and sum(int(x['called']) for x in panels) == 56, 'Plus fallback')
    require({x['uid'] for x in a} == {x['id'] for x in table('plus-280', DATA.parent)}, 'Panel IDs')
    for rows in (a, b):
        require(sorted(Counter(x['change'] for x in rows).values()) == [40] * 7, 'Panel coverage')
    joint = table('plus-joint')
    require(Counter(x['status'] for x in joint) == {'scored': 262, 'technical_error': 1}, 'Plus exceptions')
    verify([x for x in joint if x['status'] == 'scored'], 262, 151, 36, 444.88)
    verify(table('plus-recovery'), 93, 66, 7, 418.13)
    long = table('libero-90')
    verify(long, 4500, 1341, 2517, 480.06)
    require(sorted(Counter(x['task'] for x in long).values()) == [50] * 90, 'LIBERO-90 coverage')
    twin = table('robotwin-random')
    require(Counter(x['outcome'] for x in twin) == {
        'success': 39, 'failed': 186, 'expert_rejected': 50, 'expert_setup_unstable': 46,
        'expert_action_exception': 5, 'expert_index_exception': 3}, 'RoboTwin accounting')
    casa = table('robocasa-target50')
    require(sorted(Counter(x['task'] for x in casa).values()) == [5] * 50 and
            all(x['success'] == '0' for x in casa), 'Target50 coverage')
    dojo = table('robodojo-by-config')
    require(len({x['task'] for x in dojo}) == len(dojo) == 54, 'RoboDojo configurations')
    for x in dojo:
        n = lambda field: int(x[field])
        require(n('planned') == n('valid') + n('error') + n('pending') and
                n('valid') == n('success') + n('failure') and n('error') == n('reset') + n('step'),
                x['task'])
    totals = [sum(int(x[k]) for x in dojo) for k in ('planned', 'valid', 'success', 'error', 'pending')]
    require(totals == [6300, 3924, 210, 31, 2345], 'RoboDojo coverage')
    require(sum(int(x['success']) == 0 for x in dojo) == 49, 'RoboDojo zero-success count')
    extended = verify_dojo_extensions.verify(*verify_dojo_extensions.load())['updated']
    plus_total = verify_plus_completion.verify(ROOT)['total']
    require([plus_total[k] for k in ('n', 'success', 'gains', 'losses')] == [280, 164, 2, 65],
            'Plus continuation')
    times = cartons()
    require([round(t, 2) for t in times] == [101.45, 7100.70], 'Diagnostic clock')
    results = []

    def add(key, name, label, version, wins, scored, planned, tail, target, status, note):
        results.append(dict(id=key, name=name, label=label, version=version, wins=wins,
                            scored=scored, planned=planned, p95_ms=tail, target=target,
                            status=status, note=note))

    add('base', 'LIBERO Base', '40 tasks × 50 episodes', 'Joint', joint_base['successes'], 2000, 2000, round(joint_base['motion_p95_ms'], 2), 92, 'latency',
        'Success passed 92%. P95 exceeded 100 ms by 1.83 ms. Joint recovered 65 original failures and lost 3 successes. All 2,000 trials moved. The earlier Pose version scored 1,844 with P95 of 73.36 ms.')
    add('pro', 'LIBERO-PRO', 'Four changes × 40 tasks × 50 states', 'Joint', 6483, 8000, 8000, p95(pro), 80, 'met',
        'Matched against 6,082 original successes. Joint recovered 404 and lost 3. Object changes remain hardest at 70.05%. In 413 trials, the arm made no measured progress toward a task waypoint.')
    add('plus', 'LIBERO-Plus', '40 tasks × 7 changes', 'Q4 · second panel', 223, 280, 280, p95(b), 75, 'met',
        'The first panel scored 227/280. The two panels share 240 source states. Joint scored 164/280 on the first panel, gaining two successes and losing 65.')
    add('libero90', 'LIBERO-90', '90 tasks × 50 episodes', 'Full roster', 1341, 4500, 4500, p95(long), None, 'below',
        '2,517 episodes had no measured first motion. P95 covers the moving subset only.')
    add('robotwin', 'RoboTwin 2.0', 'Randomized · 50 tasks', 'Stopped', 39, 225, 250, None, None, 'below',
        '329 candidates screened. 50 expert rejections and 54 technical exceptions excluded. 25 valid outcomes still missing.')
    add('casa', 'RoboCasa365', 'Target50 · 5 seeds', 'Target kitchens', 0, 250, 250, None, None, 'below',
        'Internal Target50 protocol. All 250 attempts failed. Results from later drawer development runs are excluded.')
    add('dojo', 'RoboDojo', '54 configurations · partial', 'Four rounds',
        extended['success'], extended['valid'], extended['planned'], None, None, 'below',
        'Seven configurations complete. Excludes 31 technical exceptions and 2,329 pending trials. Block stacking scored 57/75 on standard layouts and 4/75 on random layouts. Both number arrangement variants scored 0/75.')
    return dict(as_of='2026-12-19', rows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Update the static page and checksums.')
    args = parser.parse_args()
    obj = build()
    body = 'window.AIRDIVE_CHECKPOINT = ' + json.dumps(obj, ensure_ascii=False, indent=2) + ';\n'
    seal = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n'
                   for p in sorted(DATA.glob('*.csv')))
    pairs = pro_pairs.javascript(table('pro-joint'))
    for path, content in [(SITE, body), (pro_pairs.SITE, pairs), (DATA / 'SHA256SUMS', seal)]:
        if args.write:
            path.write_bytes(content.encode())
        else:
            require(path.read_bytes() == content.encode(), 'Unexpected contents in ' + path.name)
    for r in obj['rows']:
        print(f"{r['name']:16} {r['wins']:4}/{r['scored']:<4} {100 * r['wins'] / r['scored']:6.2f}%  {r['status']}")


if __name__ == '__main__':
    main()
