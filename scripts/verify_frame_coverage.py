"""Recompute the LIBERO Goal 6-9 development panel using only the released CSV."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

CSV = Path(__file__).resolve().parents[1] / 'results' / 'frame-coverage.csv'
SHA256 = 'ce3a8513d85a0dc51ed9bc945cbf14c935753c609b2e6efdbfcecd5547c8b009'
PANELS = ('remaining',)
MOTION = 'first_motion_ms'
PROGRESS = 'task_progress_ms'
PRE = ('panel', 'task', 'episode', 'arm', 'order')
FLAGS = ('cold', 'success', 'model_ran', 'ranked', 'gate_pending', 'no_command', 'no_motion',
         'no_progress', 'motion_from_hold', 'at_limit')
COUNTS = ('preview_consumed', 'steps', 'holds', 'task_steps')
OPTIONAL = (MOTION, PROGRESS, 'task_command_ms', 'first_nonhold_ms')
CLOCKS = OPTIONAL + ('model_ms', 'request_ms', 'ready_ms', 'decision_ms', 'control_end_ms', 'policy_s', 'full_s')
DIGESTS = ('input', 'trace', 'commands', 'nonhold', 'first_task', 'first_target', 'feedback',
           'nonhold_feedback', 'program', 'scores', 'request')
HASHES = tuple(k + '_sha256' for k in DIGESTS)
COLUMNS = PRE + FLAGS + COUNTS + CLOCKS + HASHES


def require(ok, error):
    if not ok:
        raise ValueError(error)


def roster(panel):
    require(panel == 'remaining', 'Unknown panel')
    for i in range(20):
        yield 6+(i+i//4)%4, 8+i//4, 'BA' if i % 2 else 'AB'


def verify_row(r):
    require(set(r) == set(COLUMNS), 'Incorrect record shape')
    for k in FLAGS + COUNTS + ('task', 'episode', 'order'):
        require(type(r[k]) is int and r[k] >= 0 and (k not in FLAGS or r[k] in (0, 1)), 'Invalid ' + k)
    for k in CLOCKS:
        v = r[k]
        if k in OPTIONAL and v is None:
            continue
        require(type(v) in (float, int) and math.isfinite(v) and v >= 0, 'Invalid ' + k)
    n, h = r['steps'], r['holds']
    require(0 <= h <= n <= 300 and r['task_steps'] <= n-h, 'Inconsistent step counts')
    require(bool(r['at_limit']) == (n == 300 and not r['success']), 'Incorrect budget label')
    require(n or not r['success'], 'Success without a step')
    require(bool(r['no_command']) == (n == h) == (r['first_nonhold_ms'] is None), 'Command mismatch')
    require((r['task_steps'] == 0) == (r['task_command_ms'] is None), 'Task step mismatch')
    require(r['no_motion'] == (r[MOTION] is None) and r['no_progress'] == (r[PROGRESS] is None),
            'Missing event flag mismatch')
    require(not r['motion_from_hold'] or h and not r['no_motion'], 'Inconsistent hold motion')
    require(n or r['no_motion'], 'Motion without any step')
    require(r['arm'] in ('A', 'B') and r['panel'] in PANELS, 'Unknown arm or roster')
    require(r['model_ran'] == 1 and not (r['ranked'] and r['gate_pending']), 'Request use mismatch')
    require(r['arm'] != 'A' or not (r['gate_pending'] or r['preview_consumed']), 'Treatment in A')
    require(r['arm'] != 'B' or h == 0, 'Unexpected hold in B')
    require(0 < r['model_ms'] <= r['request_ms'] + .2 and 0 < r['request_ms'] <= r['ready_ms'] + .2,
            'Invalid request clock')
    require(not r['ranked'] or r['ready_ms'] <= r['decision_ms'], 'Used a future reply')
    require(0 <= r['decision_ms'] <= r['control_end_ms'] <= r['policy_s']*1000 + .01 and
            r['ready_ms'] <= r['policy_s']*1000 + .01 and 0 < r['policy_s'] <= r['full_s'], 'Invalid elapsed time')
    for k in OPTIONAL:
        require(r[k] is None or 0 <= r[k] <= r['control_end_ms'], 'Event outside the control interval')
    if r['task_steps']:
        require(r['first_nonhold_ms'] <= r['task_command_ms'], 'First command out of order')
    if not r['no_progress']:
        require(r['task_steps'] and r['task_command_ms'] <= r[PROGRESS], 'Progress before task command')
    missing = {'first_task_sha256': not r['task_steps'], 'first_target_sha256': n == h,
               'program_sha256': n == h}
    for k in HASHES:
        if missing.get(k):
            require(r[k] is None, 'Unexpected hash for an absent event')
        else:
            require(isinstance(r[k], str) and re.fullmatch('[a-f0-9]{64}', r[k]), 'Invalid ' + k)
    require(h or r['commands_sha256'] == r['nonhold_sha256'], 'Command fingerprint mismatch')


def panel_pairs(panel, rows, count=20):
    """Check order and roster before sorting A and B for paired estimates."""
    require(panel in PANELS and len(rows) == 2*count and 0 <= count <= 20, 'Incomplete panel')
    pairs = []
    for i, (task, episode, order) in enumerate(list(roster(panel))[:count]):
        run = rows[2*i:2*i+2]
        for j, r in enumerate(run):
            verify_row(r)
            require(tuple(r[k] for k in PRE) == (panel, task, episode, order[j], j+1),
                    'Roster or acquisition order mismatch')
            require(r['cold'] == int(i == 0 and j == 0), 'Cold marker mismatch')
        a, b = sorted(run, key=lambda x: x['arm'])
        require(a['input_sha256'] == b['input_sha256'], 'Different inputs within a pair')
        if a['trace_sha256'] == b['trace_sha256']:
            require(all(a[k] == b[k] for k in ('commands_sha256', 'nonhold_sha256',
                                                'feedback_sha256', 'first_task_sha256',
                                                'holds', 'steps', 'task_steps', 'success')),
                    'Conflicting trace evidence')
        pairs.append((a, b))
    return pairs


def validate(rows):
    require(len(rows) == 40, 'Expected 20 complete pairs')
    panels = {'remaining': panel_pairs('remaining', rows)}
    require(len({r['input_sha256'] for r in rows}) == 20, 'Repeated input')
    require(len({r['request_sha256'] for r in rows}) == 40, 'Repeated request')
    return panels['remaining']


def load(path=CSV):
    raw = Path(path).read_bytes().replace(b'\r\n', b'\n')
    require(hashlib.sha256(raw).hexdigest() == SHA256, 'CSV checksum mismatch')
    reader = csv.DictReader(io.StringIO(raw.decode('ascii')))
    require(tuple(reader.fieldnames or ()) == COLUMNS, 'Unexpected columns')
    rows = []
    for record in reader:
        require(None not in record and None not in record.values(), 'Malformed CSV row')
        row = {}
        for key, value in record.items():
            if key in ('arm', 'panel') or key in HASHES:
                row[key] = value or None
            elif key in CLOCKS:
                row[key] = None if key in OPTIONAL and not value else float(value)
            else:
                require(value.isdecimal(), 'Invalid count')
                row[key] = int(value)
        rows.append(row)
    return validate(rows)


def quantile(values, p):
    if not values:
        return None
    xs = sorted(values)
    pos = p*(len(xs)-1)
    i = int(pos)
    return xs[i] + (xs[math.ceil(pos)] - xs[i])*(pos-i)


def outcomes(pairs, event):
    marks = [(bool(event(a)), bool(event(b))) for a, b in pairs]
    return dict(A=sum(a for a,b in marks), B=sum(b for a,b in marks),
                gained=marks.count((False, True)), lost=marks.count((True, False)),
                both=marks.count((True, True)), neither=marks.count((False, False)))


def summarize(pairs):
    result = dict(n=len(pairs), outcomes=outcomes(pairs, lambda r: r['success']), times={}, matched={})
    for i, arm in enumerate('AB'):
        rows = [p[i] for p in pairs]
        stats = {k: sum(r[k] for r in rows) for k in FLAGS + COUNTS}
        stats.update(failed=len(rows)-stats['success'], requests=stats['model_ran'],
                     unused=stats['model_ran']-stats['ranked'], warm=len(rows)-stats['cold'])
        result[arm] = stats
    for k in (MOTION, PROGRESS):
        result[k+'_within_100'] = outcomes(pairs, lambda r: r[k] is not None and r[k] <= 100)
        result[k+'_and_success'] = outcomes(pairs, lambda r: r['success'] and r[k] is not None and r[k] <= 100)
    for k in CLOCKS:
        observed = [(a[k], b[k]) for a,b in pairs if a[k] is not None and b[k] is not None]
        group = dict(n=len(observed), B_faster=sum(b < a for a,b in observed))
        for label, series in [('A', [a for a,b in observed]), ('B', [b for a,b in observed]),
                              ('B_minus_A', [b-a for a,b in observed])]:
            group[label] = dict(p50=quantile(series, .5), p95=quantile(series, .95))
        result['times'][k] = group
    for key in DIGESTS:
        field = key + '_sha256'
        hits = [a[field] == b[field] for a,b in pairs if a[field] and b[field] and
                (key not in ('nonhold','nonhold_feedback') or not a['no_command'] and not b['no_command'])]
        result['matched'][key] = dict(equal=sum(hits), n=len(hits))
    return result


def analyze(pairs):
    strata = dict(all=pairs, warm=[p for p in pairs if not any(r['cold'] for r in p)],
                  first_pair=[p for p in pairs if any(r['cold'] for r in p)],
                  AB=[p for p in pairs if p[0]['order']==1], BA=[p for p in pairs if p[1]['order']==1])
    for t in sorted({p[0]['task'] for p in pairs}):
        strata['goal_'+str(t)] = [p for p in pairs if p[0]['task'] == t]
    strata['preview'] = [p for p in pairs if p[1]['preview_consumed']]
    strata['pending'] = [p for p in pairs if p[1]['gate_pending']]
    return {label: summarize(group) for label, group in strata.items()}


PREVIOUS = {
    'frame-combined.csv': ('fc6c69c3b75da7e367dc41f80ff78e927eeaff89870a1327fcd9f6039719835b', (0, 3, 5)),
    'frame-extensions.csv': ('31827296610bf11f707f103cfe5f8f99eecc47a7391d9fb94951454c830b783b', (1, 2, 4)),
}


def coverage(pairs, directory=CSV.parent):
    """Use only task, episode, arm, order and input identity from the earlier panels."""
    keys = {(a['task'], a['episode']) for a, _ in pairs}
    require(keys == {(t,e) for t in range(6,10) for e in range(8,13)} and len(pairs)==20,
            'Incomplete current roster')
    counts = {CSV.name: len(keys)}
    for name, (expected, tasks) in PREVIOUS.items():
        raw = (directory/name).read_bytes().replace(b'\r\n', b'\n')
        require(hashlib.sha256(raw).hexdigest()==expected, 'Prior CSV checksum mismatch')
        rows = [r for r in csv.DictReader(io.StringIO(raw.decode('ascii'))) if r.get('panel','tasks')=='tasks']
        require(len(rows)==30, 'Incomplete prior roster')
        for i in range(15):
            task, episode = tasks[i%3], 8+i//3
            first, second = rows[2*i:2*i+2]
            require(first['input_sha256']==second['input_sha256'], 'Unmatched prior inputs')
            for j,r in enumerate((first, second)):
                require((int(r['task']), int(r['episode']), r['arm'], int(r['order'])) ==
                        (task, episode, ('AB' if i%2==0 else 'BA')[j], j+1), 'Prior schedule drift')
            require((task, episode) not in keys, 'Repeated task and episode')
            keys.add((task, episode))
        counts[name] = 15
    require(keys == {(t,e) for t in range(10) for e in range(8,13)}, 'Incomplete combined roster')
    return dict(tasks=10, episodes=list(range(8,13)), pairs=len(keys), pairs_by_file=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--coverage', action='store_true', help='Check task and episode coverage only')
    args = parser.parse_args()
    verified = load()
    if args.coverage:
        print(json.dumps(coverage(verified), indent=2))
        return
    reports = {'remaining': analyze(verified)}
    if args.json:
        print(json.dumps(reports['remaining'], indent=2, allow_nan=False))
        return
    print('LIBERO Goal development pairs, A / B. P95 uses only pairs with both observations.')
    print('Panel    Group       N   Success   Motion+win <=100 ms   Motion P95 (ms)   N timed   Ranked / requests')
    for panel, groups in reports.items():
        for label, s in groups.items():
            motion = s['times'][MOTION]
            times = ' / '.join('NA' if motion[a]['p95'] is None else f"{motion[a]['p95']:.2f}" for a in 'AB')
            def counts(x):
                return ' / '.join(str(x[a]) for a in 'AB')
            used = '   '.join(f"{s[a]['ranked']}/{s[a]['requests']}" for a in 'AB')
            print(f"{panel:8} {label:11} {s['n']:2}   {counts(s['outcomes']):9} "
                  f"{counts(s[MOTION+'_and_success']):20} {times:17} {motion['n']:5}     {used}")

if __name__ == '__main__':
    main()
