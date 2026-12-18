"""Recalculate each stage of the development study. No simulator needed."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

SOURCE = Path(__file__).resolve().parents[1] / 'results' / 'stack-recovery.csv'
PIN = '668400d2d1b912af8a78d2eab69c819c274689a76e7e2e54e943ad914486f991'
ROSTER = ((12, 0), (13, 1), (9, 2), (8, 2), (14, 1), (21, 0))
SETS = {'consensus': (1, 2, 3, 4, 5, 6), 'memory': (1, 2, 3, 4, 5, 6), 'local': (3, 6)}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(file=SOURCE):
    data = file.read_bytes()
    check(hashlib.sha256(data).hexdigest() == PIN, 'unexpected stack recovery export')
    rows = list(csv.DictReader(data.decode('ascii').splitlines()))
    for row in rows:
        for name in ('position', 'episode', 'seed', 'session_first', 'success', 'steps',
                     'home_reached', 'ik_misses', 'calls'):
            row[name] = int(row[name])
        for name in ('first_motion_ms', 'reset_s', 'policy_s', 'full_s', 'score'):
            row[name] = float(row[name]) if row[name] else None
    return rows


def analyze(rows):
    by_mode = {mode: {} for mode in SETS}
    records = set()
    for row in rows:
        mode, pos = row['mode'], row['position']
        check(mode in SETS and pos in SETS[mode], 'unregistered case')
        check(pos not in by_mode[mode], 'duplicate case')
        check(ROSTER[pos-1] == (row['episode'], row['seed']), 'incorrect layout')
        check(row['session_first'] == int(pos == SETS[mode][0]), 'session start')
        check(row['session'] == ('02' if mode == 'consensus' and pos % 2 else '01'), 'session')
        check(all(row[k] in (0, 1) for k in ('success', 'home_reached')), 'invalid flag')
        n = len(row['decisions'].split('|'))
        check(0 <= row['calls'] <= n <= 4 and 0 < row['steps'] <= 550, 'budget')
        for key in ('source_sha256', 'depth_sha256', 'state_sha256', 'rgb_sha256'):
            check(re.fullmatch('[0-9a-f]{64}', row[key]), 'bad digest')
        check(row['source_sha256'] not in records, 'duplicate record')
        records.add(row['source_sha256'])
        for name in ('reset_s', 'policy_s', 'full_s', 'score'):
            check(math.isfinite(row[name]) and row[name] >= 0, 'invalid value')
        check(abs(row['reset_s'] + row['policy_s'] - row['full_s']) < .005, 'elapsed time')
        ms = row['first_motion_ms']
        check(ms is None or 0 <= ms <= row['policy_s'] * 1000, 'motion time')
        by_mode[mode][pos] = row

    output = {}
    for mode, group in by_mode.items():
        check(sorted(group) == list(SETS[mode]), 'incomplete coverage')
        trials = list(group.values())
        times = [r['first_motion_ms'] for r in trials if r['first_motion_ms'] is not None]
        output[mode] = dict(runs=len(trials), solved=sum(r['success'] for r in trials),
                            solved_and_home=sum(r['success'] * r['home_reached'] for r in trials),
                            model_calls=sum(r['calls'] for r in trials),
                            no_model=sum(r['calls'] == 0 for r in trials),
                            missing_motion=len(trials)-len(times),
                            median_motion_ms=median(times) if times else None,
                            median_episode_s=median(r['full_s'] for r in trials))
        if mode != 'consensus':
            baseline = by_mode['consensus' if mode == 'memory' else 'memory']
            output[mode]['identical_initial_inputs'] = sum(
                all(r[k] == baseline[r['position']][k]
                    for k in ('state_sha256', 'depth_sha256', 'rgb_sha256'))
                for r in trials)
    return output


if __name__ == '__main__':
    print(json.dumps(analyze(read_rows()), indent=2, allow_nan=False))
