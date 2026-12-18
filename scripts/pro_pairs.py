"""Join the two PRO rosters, validate every state and export the paired task explorer."""
import csv
from hashlib import sha256
import json
import math
import re

from scripts import pro_report
from scripts.base_report import ROOT, check

DATA = ROOT / 'results/checkpoint/pro-joint.csv'
SITE = ROOT / 'docs/pro-joint.js'
OPTIONAL = ('motion_ms', 'progress_ms', 'task_command_ms', 'success_end_ms', 'startup_s')


def index(rows):
    entries = {}
    digests = set()
    for row in rows:
        r = dict(row)
        uid = r['uid']
        check(uid not in entries, 'Duplicate paired input')
        digest = r['record_sha256']
        check(re.fullmatch('[a-f0-9]{64}', digest) and digest not in digests, 'Invalid trial digest')
        digests.add(digest)
        for k in ('old_success', 'success', 'cold', 'ranked'):
            check(r[k] in ('0', '1'), 'Invalid flag ' + k)
            r[k] = int(r[k])
        for k in ('task', 'episode', 'seed', 'n_steps', 'holds', 'budget', 'shard'):
            r[k] = int(r[k])
        check(0 <= r['holds'] <= r['n_steps'] <= r['budget'], 'Step budget')
        for k in (*OPTIONAL, 'model_ms', 'request_ms', 'full_s', 'control_end_ms'):
            if k in OPTIONAL and r[k] == '':
                r[k] = None
                continue
            r[k] = float(r[k])
            check(math.isfinite(r[k]) and r[k] >= 0, 'Invalid clock ' + k)
        check(bool(r['cold']) == (r['startup_s'] is not None), 'Unexpected service startup')
        check(bool(r['success']) == (r['success_end_ms'] is not None), 'Missing outcome clock')
        check(r['progress_ms'] is None or (r['task_command_ms'] is not None and
              r['task_command_ms'] <= r['progress_ms']), 'Waypoint progress before command')
        entries[uid] = r
    return entries


def pairs(rows):
    old, manifests = pro_report.verify()
    entries = index(rows)
    for (stage, shard), roster in manifests.items():
        for i, line in enumerate(roster.splitlines()):
            job = json.loads(line)
            uid = sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
            check(uid in entries, 'Missing paired input')
            r = entries[uid]
            check((r['stage'], r['shard'], r['cold']) == (stage, shard, int(i == 0)), 'Stage mismatch')
    out = []
    for a in old:
        b = entries.pop(a['id'])
        check(b['family'] + '_' + b['axis'] == a['suite'] and
              all(a[k] == b[k] for k in ('task', 'episode', 'seed', 'budget')), 'Changed input')
        check(a['success'] == b['old_success'], 'Wrong paired outcome')
        out.append(b)
    check(len(out) == 8000 and not entries, 'Paired roster size')
    return out


def compact(r):
    t = r['motion_ms']
    bits = (r['success'] | r['ranked'] << 1 | (r['progress_ms'] is None) << 2 |
            (t is not None and t <= 100) << 3 | (r['full_s'] <= 20) << 4 | r['old_success'] << 5)
    return [bits, t, round(r['full_s'], 5), r['progress_ms']]


def javascript(rows):
    matrix = [compact(r) for r in pairs(rows)]
    return 'window.AIRDIVE_PRO_JOINT = ' + json.dumps(matrix, separators=(',', ':')) + ';\n'


if __name__ == '__main__':
    with DATA.open(encoding='utf-8', newline='') as f:
        check(javascript(csv.DictReader(f)) == SITE.read_text(encoding='utf-8'), 'Stale PRO comparison')
    print('Verified the paired matrix for 8,000 trials.')
