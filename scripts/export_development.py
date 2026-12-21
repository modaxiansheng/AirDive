"""Export allowlisted fields from local development job records. Never run a policy."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re


def numeric(value):
    if value is None or isinstance(value, (bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, list) and all(numeric(it) for it in value)


def numbers(row, fields):
    return {k: row[k] for k in fields.split() if k in row and numeric(row[k])}


def execution(d):
    out = numbers(d, 'steps budget seconds first_move_ms reset_s end_to_end_s holds '
                     'first_command_ms first_motion_ms policy_s full_s control_hz tick_period_p99_ms '
                     'tick_count sim_timestep_s timestep_s tick_times_ms command_motion_ms '
                     'first_motion_m displacement_mm first_mm_step rewards')
    for key in ('mode', 'selected', 'speculative'):
        if d.get(key) in ('serial', 'stream', 'overlap', 'compound', 'bowls', 'groceries', 'fixtures', 'uncover'):
            out[key] = d[key]
    out['reported_error'] = bool(d.get('error'))
    out['failure_reported'] = bool(d.get('failure'))
    if 'result' in d:
        out['result'] = numbers(d['result'], 'success score episode_return final_reward mean_reward '
                                'peak_reward truncated settling_steps resolution')
    if isinstance(d.get('model'), dict):
        model = d['model']
        out['model'] = numbers(model, 'prompt_tokens cached_tokens model_ms request_ms service_ms '
                               'request_start_ms reply_ms peak_mib first_token_ms source_ms total_ms tokens')
        if model.get('route') in ('compound', 'bowls', 'groceries', 'fixtures'):
            out['model']['route'] = model['route']
        if isinstance(model.get('scores'), dict):
            out['model']['scores'] = numbers(model['scores'], 'A B C D')
    if isinstance(d.get('motion'), dict):
        out['motion'] = numbers(d['motion'], 'ms step tick displacement_m prior_max_m origin xyz')
    if 'attempted' in d:
        out['attempted'] = [s for s in d['attempted'] if s in ('compound', 'bowls', 'groceries', 'fixtures')]
    for key, fields in {
        'moves': 'at_step start_ms steps end_ms xyz actual opening yaw aperture pitch lean origin_xyz error_m',
        'segments': 'at_step steps xyz actual',
        'plans': 'at_step first_token_ms source_ms total_ms start_ms tokens peak_mib camera_ms model_valid '
                 'grounding_iou source_iou destination_iou',
        'tick_commands': 'step start_ms first_tick last_tick end_ms',
        'actions': 'start_ms end_ms action xyz',
    }.items():
        if not isinstance(d.get(key), list):
            continue
        events = []
        for item in d[key]:
            row = numbers(item, fields)
            if item.get('arm') in ('left', 'right'):
                row['arm'] = item['arm']
            if key in ('moves', 'segments') and re.fullmatch('[a-z][a-z ]{0,34}', str(item.get('phase'))):
                row['phase'] = item['phase']
            events.append(row)
        out[key] = events
    return out


def category(d):
    if 'result' in d:
        return 'binary' if type(d['result'].get('success')) is bool else 'reward'
    if 'candidate' in d:
        return 'comparison' if 'original' in d else 'candidate'
    if 'error' in d:
        return 'error'
    if 'displacement_mm' in d:
        return 'displacement'
    raise ValueError('Unknown record type')


def release(source, dest):
    if source.resolve() == dest.resolve() or dest.exists():
        raise ValueError('Choose a new output folder')
    dest.mkdir(parents=True)
    groups, jobs, counts = {}, {}, Counter()
    ledgers = []
    for path in sorted(source.rglob('*.json')):
        if path.is_symlink() or path.resolve().parent != path.parent.resolve():
            raise ValueError('Refusing a linked input')
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict) or 'job' not in data:
            continue
        job = data['job']
        suite = job.get('suite')
        if not suite:
            suite = ('robocasa' if 'split' in job else
                     'dm_control' if 'environment_name' in job else 'robosuite')
        if not re.fullmatch('libero_(?:10|90|object|goal|spatial)(?:_lan|_task|_object|_swap)?|'
                            'robotwin|gym_aloha|dm_control|robosuite|robocasa', suite):
            raise ValueError('Unknown suite')
        run = groups.setdefault(path.parent, f'R{len(groups) + 1:03d}')
        identity = json.dumps(job, sort_keys=True, separators=(',', ':'))
        alias = jobs.setdefault(identity, f'J{len(jobs) + 1:04d}')
        idx = len(ledgers) + 1
        meta = {'record': idx, 'batch': run, 'job': alias, 'suite': suite, 'kind': category(data)}
        if job.get('variant') in ('base', 'pro', 'plus'):
            meta['variant'] = job['variant']
        event = dict(meta, **execution(data))
        for side in ('candidate', 'original'):
            if isinstance(data.get(side), dict):
                event[side] = execution(data[side])
        event['result'] = event.get('result', {})
        verdict = event['result'].get('success')
        counts[meta['kind']] += 1
        ledgers.append(dict(meta, success='' if verdict is None else int(verdict),
                            steps=event.get('steps'), moves=len(event.get('moves', [])),
                            plans=len(event.get('plans', []))))
        with (dest / f'events-{(idx - 1)//250:02d}.jsonl').open('a', encoding='ascii') as stream:
            stream.write(json.dumps(event, separators=(',', ':'), sort_keys=True, allow_nan=False)+'\n')
    with (dest/'index.csv').open('w', encoding='ascii', newline='') as out:
        w = csv.DictWriter(out, 'record batch job suite kind variant success steps moves plans'.split(),
                           lineterminator='\n')
        w.writeheader()
        w.writerows(ledgers)
    manifest = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n'
                       for p in sorted(dest.iterdir()))
    (dest/'SHA256SUMS').write_text(manifest, encoding='ascii')
    print(len(groups), 'batches,',len(jobs),'job definitions,', len(ledgers), 'records', dict(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    release(args.source, args.dest)
