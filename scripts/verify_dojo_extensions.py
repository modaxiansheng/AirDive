"""Verify three additive RoboDojo panels without modifying the dated checkpoint."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / 'results/checkpoint/robodojo-by-config.csv'
CSV = ROOT / 'results/dojo-extensions.csv'
BASE_SHA = '204b8c500159e0e5c73fc62593c4ae2bd51710590f29cf799c5e584a3ece6477'
CSV_SHA = '76429bed3509df5c7ecc6209772e9889fe6e3b7d3e455010d816d0e41f7f4a43'
ROSTER_SHA = '2b228998c5701b3b48a91cdb0c466f43e52f63f2e3799f3e28b85637f0f73870'
# Sorted, newline-separated IDs of the scored inputs in the original six groups.
PRIOR = {
    'stack_bowls': '7fbf1073687e6ac1562cedadc8b202750794598eefe3421861b98abd9adcc611',
    'stack_bowls_random': '5641c45146fc783e123d009bed2173675a545efd140d8c49db6b22cf5010af45',
    'stack_blocks': 'b1ab544ec4ee99ea9756647333ea6fed0be60c7e3d3d449131aadffbcabffbd5',
    'arrange_largest_number': '21bcc30ab3dfcf972dbaab87385b5d2c003eac695c7b47bea401975ee7ec5b13',
    'arrange_largest_number_random': 'adac4a2c3da54bce1a794d3ee403e84b70783948f170f0150fdd850dbec27868',
    'stack_blocks_random': '9dd19c678515c91806e41f51252fbe9edb5a99cd1919736bc6ce6a4786ec98dc',
}
PANELS = {'bowls': 5, 'blocks': 4, 'mixed': 7}
SETTINGS = {
    'stack_bowls': ('bowls', 800),
    'stack_bowls_random': ('bowls', 800),
    'stack_blocks': ('blocks', 550),
    'stack_blocks_random': ('mixed', 550),
    'arrange_largest_number': ('mixed', 1050),
    'arrange_largest_number_random': ('mixed', 1050),
}
MOTION = {'first_motion_step', 'first_motion_ms', 'displacement_m'}
TEXT = {'panel', 'uid', 'task', 'record_sha256', 'first_planner', 'exposure'}
DECIMALS = {'score', 'first_motion_ms', 'displacement_m', 'reset_s', 'policy_s', 'startup_s'}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def uid(task, seed, layout):
    job = dict(suite='robodojo', task=task, seed=seed, episode=layout)
    return digest(json.dumps(job, sort_keys=True).encode())[:16]


def fingerprint(ids):
    return digest('\n'.join(sorted(ids)).encode())


def read(path, checksum):
    data = Path(path).read_bytes().replace(b'\r\n', b'\n')
    require(digest(data) == checksum, 'CSV checksum mismatch')
    return list(csv.DictReader(io.StringIO(data.decode('utf-8'))))


def load(checkpoint=CHECKPOINT, extension=CSV):
    base = [{k: v if k in ('task', 'dimension') else int(v) for k, v in row.items()}
            for row in read(checkpoint, BASE_SHA)]
    extra = [{k: v if k in TEXT else None if not v and k in MOTION | {'startup_s'}
              else float(v) if k in DECIMALS else int(v)
              for k, v in row.items()} for row in read(extension, CSV_SHA)]
    return base, extra


def coverage(rows):
    keys = ('planned', 'valid', 'success', 'failure', 'error', 'pending')
    result = {k: sum(r[k] for r in rows) for k in keys}
    result.update(complete=sum(r['planned'] == r['valid'] for r in rows), configurations=len(rows))
    return result


def check_base(rows):
    require(len(rows) == len({r['task'] for r in rows}) == 54, 'Configuration count')
    full = set()
    for r in rows:
        require(r['planned'] in (75, 150) and r['valid'] == r['success'] + r['failure']
                and r['planned'] == r['valid'] + r['error'] + r['pending']
                and r['error'] == r['reset'] + r['step'], 'Configuration accounting')
        seeds = [r['seed' + str(s)] for s in range(3)]
        require(sum(seeds) == r['valid'] and all(0 <= n <= r['planned'] // 3 for n in seeds),
                'Seed accounting')
        full.update(uid(r['task'], s, j) for s in range(3) for j in range(r['planned'] // 3))
    require(len(full) == 6300 and fingerprint(full) == ROSTER_SHA, 'Registered roster')
    require(coverage(rows) == dict(planned=6300, valid=3924, success=210, failure=3714,
                                   error=31, pending=2345, complete=1, configurations=54),
            'Original checkpoint changed')


def check_row(r):
    task = r['task']
    require(task in PRIOR and r['panel'] == SETTINGS[task][0],
            'Configuration outside panel')
    require(0 <= r['seed'] < 3 and 0 <= r['layout'] < 25
            and r['uid'] == uid(task, r['seed'], r['layout']), 'Input identity')
    require(re.fullmatch('[0-9a-f]{64}', r['record_sha256']), 'Record digest')
    require(r['success'] in (0, 1) and 0 <= r['score'] <= 100
            and (not r['success'] or r['score'] == 100), 'Native score')
    require(r['budget'] == SETTINGS[task][1]
            and 0 <= r['home_steps'] <= r['steps'] <= r['budget']
            and 0 <= r['ik_misses'] <= r['steps'] - r['home_steps'], 'Action accounting')
    require((r['position'] == 1) == (r['startup_s'] is not None), 'Startup attribution')
    missing = {k for k in MOTION if r[k] is None}
    if missing:
        # The three missing events in this ledger have no native steps at all.
        require(missing == MOTION and r['steps'] == 0 and not r['success'], 'Missing motion evidence')
    for k in DECIMALS - missing:
        if k == 'startup_s' and r[k] is None:
            continue
        require(r[k] is not None and math.isfinite(r[k]) and r[k] >= 0, 'Invalid clock or score')
    if not missing:
        require(1 <= r['first_motion_step'] <= r['steps'] - r['home_steps']
                and r['displacement_m'] >= .001 and r['first_motion_ms'] <= 1000*r['policy_s'] + .01,
                'Motion evidence')
    require(1 <= r['plans'] == r['model_calls'] + r['rgbd_calls'] <= 4
            and 0 <= r['model_rejected_with_steps'] <= r['model_rejected'] <= r['model_calls']
            and 0 <= r['rgbd_rejected'] <= r['rgbd_calls']
            and r['model_tokens'] >= r['model_calls']
            and bool(r['model_calls']) == bool(r['model_tokens']), 'Planner counts')
    require((r['first_planner'] == 'Qwen3.5-4B' and r['model_calls'])
            or (r['first_planner'] == 'rgbd-faces' and r['rgbd_calls']), 'First planner')
    require(r['exposure'] in ('same_input', 'related_layout', 'registered', 'unknown'), 'Exposure')


def panel_summary(rows):
    moving = [r for r in rows if r['first_motion_ms'] is not None]
    later = sorted(r['first_motion_ms'] for r in moving if r['position'] > 1)
    p95 = None
    if later:
        x = .95 * (len(later) - 1)
        lo, hi = math.floor(x), math.ceil(x)
        p95 = later[lo] + (x-lo)*(later[hi]-later[lo])
    result = {k: sum(r[k] for r in rows) for k in (
        'success', 'plans', 'model_calls', 'model_tokens', 'model_rejected',
        'model_rejected_with_steps', 'rgbd_calls', 'rgbd_rejected')}
    result.update(episodes=len(rows), model_episodes=sum(r['model_calls'] > 0 for r in rows),
                  no_motion=len(rows)-len(moving),
                  motion_within_100ms=sum(r['first_motion_ms'] <= 100 for r in moving),
                  success_within_100ms=sum(r['first_motion_ms'] <= 100 and r['success'] for r in moving),
                  startup_s=rows[0]['startup_s'], first_episode_ms=rows[0]['first_motion_ms'],
                  later_n=len(later), later_p95_ms=p95)
    return result


def verify(base, extra):
    check_base(base)
    require([(r['panel'], r['position']) for r in extra] ==
            [(p, i+1) for p, n in PANELS.items() for i in range(n)], 'Missing or reordered rows')
    require(len({r['uid'] for r in extra}) == len({r['record_sha256'] for r in extra}) == sum(PANELS.values()),
            'Duplicate extension input or record')
    for r in extra:
        check_row(r)
    merged = {r['task']: r.copy() for r in base}
    for task, expected in PRIOR.items():
        current = merged[task]
        additions = [r for r in extra if r['task'] == task]
        universe = {uid(task, s, j) for s in range(3) for j in range(25)}
        prior_ids = universe.difference(r['uid'] for r in additions)
        require(len(prior_ids) == current['valid'] and fingerprint(prior_ids) == expected,
                'Prior UID set mismatch')
        require(current['pending'] == len(additions) and current['error'] == 0, 'Pending slots')
        for r in additions:
            current['valid'] += 1
            current['pending'] -= 1
            current['success' if r['success'] else 'failure'] += 1
            current['seed' + str(r['seed'])] += 1
        require(all(current['seed' + str(s)] == 25 for s in range(3)), 'Incomplete seed')
    result = coverage(list(merged.values()))
    require(result == dict(planned=6300, valid=3940, success=214, failure=3726,
                           error=31, pending=2329, complete=7, configurations=54), 'Merged coverage')
    return dict(checkpoint=coverage(base), updated=result,
                configurations={k: merged[k] for k in PRIOR},
                panels={p: panel_summary([r for r in extra if r['panel'] == p]) for p in PANELS})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    print(json.dumps(verify(*load(args.checkpoint)), indent=2, allow_nan=False))
