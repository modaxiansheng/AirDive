"""python3 run/compare.py PHASE [--policy NAME] [--start NAME] : the episodes that you have run against the recorded ones in episodes.csv.gz. Standard library only, FIVE_HOME must be set.
start: state and furniture of the simulator after the ten settling steps are bit for bit the same. commands: every command that the policy or the step sent is the same.
The start must agree. The outcome may differ, because the renderer does not repeat images exactly on the Spatial tasks and other hardware rounds differently: in the study 15 of 200 repeats with new policy seeds changed their outcome."""
import argparse
import csv
import gzip
import json
import sys

import common

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument('phase', choices=list(common.LIST))
a.add_argument('--start', default='')
a.add_argument('--policy', choices=list(common.POLICY))
a = a.parse_args()
with gzip.open(common.S / 'episodes.csv.gz', 'rt', newline='', encoding='utf8') as f:
    old = {r['eid']: r for r in csv.DictReader(f)}
with open(common.S / 'policy/weights.tsv', newline='', encoding='utf8') as f:
    known = {r['policy']: r['folder_sha256'] for r in csv.DictReader(f, delimiter='\t')}
n = same = bad = 0
print(f"{'episode':28}{'recorded':>16}{'here':>16}  outcome  start  commands  weights")
for r in common.rows(a.phase):
    f = common.H / 'data' / a.phase / 'out' / f"{r['eid']}.json"
    if a.policy and r['policy'] != a.policy:
        continue
    if a.start not in ('', r['eid'].split('-', 1)[1].rsplit('-', 2)[0]):
        continue
    if not f.is_file() or r['eid'] not in old:
        print(f"{r['eid']:28} missing result or reference")
        bad += 1
        continue
    x, y = json.loads(f.read_text()), old[r['eid']]
    if x.get('dropped'):
        print(f"{r['eid']:28} has no result: {x['reason']}")
        bad += 1
        continue

    def word(success, steps):
        return f"{'success' if int(success) else 'failure'} {steps:>4}"
    start = (x['state_hash'], x['scene_hash']) == (y['state_hash'], y['scene_hash'])
    weights = x['weights_sha'] == known[r['policy']]
    ok = int(y['success']) == x['success']
    n, same, bad = n + 1, same + ok, bad + (not start or not weights)
    print(f"{r['eid']:28}{word(y['success'], y['steps']):>16}{word(x['success'], x['steps']):>16}  {'same' if ok else 'OTHER':7}  {'same' if start else 'OTHER':5}  "
          f"{'same' if x['commands'] == y['commands_hash'] else 'other':8}  {'same' if x['weights_sha'] == known[r['policy']] else 'OTHER'}")
print(f'{n} episodes, {same} with the recorded outcome, {bad} missing, dropped or with a start or weight mismatch')
sys.exit(bool(bad or not n))
