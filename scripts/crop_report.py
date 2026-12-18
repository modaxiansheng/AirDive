"""Check the position-swap diagnostic and the separate paired request study."""
import argparse
import json
from math import ceil, isfinite
import re
from statistics import median

from scripts.checkpoint_report import ROOT, table, require


def dist(rows, key):
    v = sorted(float(r[key]) for r in rows)
    require(v and all(isfinite(t) and t >= 0 for t in v), key)
    p = (len(v) - 1) * .95
    q = v[int(p)] + (p - int(p)) * (v[ceil(p)] - v[int(p)])
    return round(median(v), 2), round(q, 2)


def trials(rows):
    expected = {f'{i:02d}-{arm}' for i in range(14) for arm in ('ABDEF' if i < 12 else 'ADEF')}
    data = {r['tag']: r for r in rows}
    require(len(rows) == 68 and set(data) == expected, 'Incomplete position study')
    require(len({r['json_sha'] for r in rows}) == 68, 'Duplicate record')
    for i in range(14):
        base = data[f'{i:02d}-E']
        control = i >= 12
        for arm in ('ADEF' if control else 'ABDEF'):
            row = data[f'{i:02d}-{arm}']
            require(row['arm'] == arm, 'Incorrect arm')
            for k in ('condition', 'episode', 'target_index', 'initial_sha', 'settled_sha'):
                require(row[k] == base[k], 'Unmatched ' + k)
            for k in ('json_sha', 'initial_sha', 'settled_sha', 'action_sha', 'feedback_sha'):
                require(re.fullmatch(r'[a-f0-9]{64}', row[k]), 'Malformed ' + k)
            require((row['condition'] == 'control') == control, 'Incorrect control')
            require(row['success'] in ('0', '1'), 'Missing outcome')
            if arm in 'DEF' or control:
                require(all(row[k] == base[k] for k in ('action_sha', 'feedback_sha', 'steps', 'success')),
                        'Trajectory disagreement')
            if control or arm in 'AB':
                require(not any(row[k] for k in ('panel', 'raw_sha', 'rtt_ms')), 'Unexpected model query')
                continue
            require(row['panel'] in ('LR', 'RL') and row['reversed'] in ('0', '1'), 'Bad visual votes')
            chosen = int(row['panel'][0] == 'R') ^ int(row['reversed'])
            require(str(chosen) == row['selected'] == row['target_index'], 'Wrong package')
            require(row['raw_sha'] == base['raw_sha'] and bool(row['raw_sha']), 'RGB mismatch')
            require(0 < float(row['compute_ms']) <= float(row['rtt_ms']) <= float(row['choice_ms']),
                    'Request timing')
            require(0 < float(row['issue_ms']) <= float(row['on_target_ms']) <= float(row['full_ms']),
                    'Motion timing')
    for episode in range(40, 46):
        subset = [x for x in rows if x['arm'] == 'E' and int(x['episode']) == episode]
        require(len(subset) == 2 and {x['condition'] for x in subset} == {'original', 'swap'} and
                len({x['initial_sha'] for x in subset}) == 2, 'Position swap missing')
    for key, arms, wins in [('original', 'ABDEF', [0, 6, 6, 6, 6]),
                            ('swap', 'ABDEF', [0, 0, 6, 6, 6]), ('control', 'ADEF', [2] * 4)]:
        for branch, count in zip(arms, wins):
            group = [x for x in rows if x['condition'] == key and x['arm'] == branch]
            require(len(group) == (2 if key == 'control' else 6) and
                    sum(int(x['success']) for x in group) == count, 'Outcome mismatch')
    return data


def requests(rows, data):
    require(len(rows) == 26, 'Expected two warm-ups and 24 measured requests')
    for n, r in enumerate(rows):
        i = max(0, n // 2 - 1)
        order = ('raw', 'compact') if i % 2 == 0 else ('compact', 'raw')
        require(r['stem'] == f'{i:02d}-E' and int(r['n']) == n and r['codec'] == order[n % 2] and
                int(r['warmup']) == int(n < 2), 'Request order')
        base = data[r['stem']]
        require(r['source'] == base['json_sha'] and r['expected'] == base['raw_sha'] and
                r['selected'] == base['selected'] and r['ballots'] == base['panel'] and
                float(r['max_abs']) == 0, 'Changed prediction or input')
        require(0 < float(r['compute_ms']) + float(r['decode_ms']) <= float(r['elapsed_ms']),
                'Bad service clock')
    raw, compact = ([r for r in rows[2:] if r['codec'] == c] for c in ('raw', 'compact'))
    ratios = [float(a['elapsed_ms']) / float(b['elapsed_ms']) for a, b in zip(raw, compact)]
    require(min(ratios) > 1 and round(median(ratios), 2) == 4.22, 'Latency ratio')
    return {r[0]['codec']: {k: dist(r, k) for k in ('packet', 'elapsed_ms')} for r in (raw, compact)}


def report():
    data = trials(table('crop-trials'))
    replay = requests(table('crop-requests'), data)
    warm = {arm: [data[f'{i:02d}-{arm}'] for i in range(1, 12)] for arm in 'DEF'}
    stages = {arm: {k: dist(rows, k) for k in ('compute_ms', 'rtt_ms', 'on_target_ms', 'full_ms')}
              for arm, rows in warm.items()}
    return replay, stages


SITE = ROOT / 'docs' / 'crop-data.js'


def payload():
    data = trials(table('crop-trials'))
    # Initial pair and both controls are outside the warm native chart.
    keys = ['first_motion_ms', 'rtt_ms', 'on_target_ms', 'full_ms']
    values = [[[float(data[f'{i:02d}-{a}'][k]) for k in keys] for a in 'EF'] for i in range(1, 12)]
    return 'window.AIRDIVE_CROPS = ' + json.dumps(values, allow_nan=False, separators=(',', ':')) + ';\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    replay, stages = report()
    if args.write:
        SITE.write_text(payload(), encoding='utf-8')
    require(payload() == SITE.read_text(encoding='utf-8'), 'Stale crop study chart')
    print('Median and P95. Times in milliseconds, packet length in bytes.')
    print('Request replay', replay)
    for arm, stats in stages.items():
        print('Native run', arm, stats)
