"""Verify the single-task number-card study without starting the simulator."""
from collections import Counter
from hashlib import sha256
import json
import math
import re

from scripts.checkpoint_report import require, table


def check(rows):
    expected = {(s, i) for s in range(3) for i in range(50)}
    require(len(rows) == 150 and len({x['record_sha256'] for x in rows}) == 150, 'Trial count')
    require(Counter(int(x['stage']) for x in rows) == Counter(dict(enumerate([4, 4] + [15] * 9 + [7]))),
            'Batch sizes')
    require(len({x['rgb_sha256'] for x in rows}) == 150 and
            len({x['observation_sha256'] for x in rows}) == 1, 'Observation diversity')
    require(sum(int(x['first']) for x in rows) == 12 and
            len({x['stage'] for x in rows if x['first'] == '1'}) == 12, 'Startup groups')
    for x in rows:
        s, i = int(x['seed']), int(x['layout'])
        require((s, i) in expected, 'Seed or layout repeated')
        expected.remove((s, i))
        job = dict(suite='robodojo', task='press_by_number', seed=s, episode=i)
        require(sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16] == x['uid'], 'Trial ID')
        require(re.fullmatch('[a-f0-9]{64}', x['record_sha256']), 'Record digest')
        require(x['success'] in ('0', '1') and float(x['score']) == 100 * int(x['success']), 'Outcome')
        require(0 <= int(x['home_steps']) <= int(x['steps']) <= 700, 'Step budget')
        require(1 <= int(x['plans']) <= 4 and x['home_reached'] in ('0', '1'), 'Protocol')
        require(int(x['strokes']) == int(x['releases']) >= 0, 'Unmatched release')
        require(0 < float(x['full_s']) < math.inf and
                (not x['motion_ms'] or 0 <= float(x['motion_ms']) <= float(x['full_s']) * 1000), 'Clocks')
        if x['prior_success']:
            require(x['prior_success'] in ('0', '1') and x['same_text'] == '1' and
                    x['same_rgb'] in ('', '0') and re.fullmatch('[a-f0-9]{64}', x['prior_sha256']),
                    'Earlier record')
        else:
            require(not any(x[k] for k in ('same_text', 'same_rgb', 'prior_sha256')), 'Unmatched prior')
    require(not expected, 'Layout missing')
    wins = [x for x in rows if x['success'] == '1']
    require(Counter(x['seed'] for x in wins) == {'0': 44, '1': 45, '2': 43}, 'Seed totals')
    require(all(x['home_reached'] == '0' and int(x['home_steps']) == 16 for x in wins), 'Home checks')
    require(Counter((x['route'], x['success']) for x in rows) == {('rgbd', '1'): 132, ('model', '0'): 18},
            'Dispatch totals')
    require(sum(int(x['strokes']) for x in rows) == 1578, 'Stroke total')
    prior = [x for x in rows if x['prior_success']]
    require(Counter((x['prior_success'], x['success']) for x in prior) ==
            {('1', '1'): 2, ('0', '1'): 62, ('0', '0'): 9}, 'Overlapping outcomes')
    require(sum(x['same_rgb'] == '0' for x in prior) == 10, 'Camera coverage')
    require(sum(not x['motion_ms'] for x in rows) == 11, 'Missing motion')
    return len(wins), len(rows)


if __name__ == '__main__':
    successes, count = check(table('dojo-number'))
    print(f'Number-card development study  {successes}/{count} native successes')
    print('Matched IDs  2/73 → 64/73. No matching first-frame digests established.')
