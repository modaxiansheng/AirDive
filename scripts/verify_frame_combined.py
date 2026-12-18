"""Check joint frame reuse and ready-only ranking on paired LIBERO Goal development starts.

The control waits if ranking is necessary. The combined setting takes the
ranking only when ready and otherwise uses the fixed order. Both issue a
fresh model request. A request can finish without affecting selection.
The previous reuse-only run is a separate experiment on the same starts.

The shared verifier defines input and trace fingerprints. The extra digests
identify the complete command list, first task command, first geometric
target, non-hold commands, feedback, non-hold feedback, ordered waypoint
program and model scores. Comparisons are exact at the recorded precision.
Removing holds affects comparisons only. All clocks retain the wait.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

if __package__:
    from . import verify_frame_reuse as base
else:
    import verify_frame_reuse as base


ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / 'results/frame-combined.csv'
SVG = ROOT / 'docs/frame-combined.svg'
SHA256 = 'fc6c69c3b75da7e367dc41f80ff78e927eeaff89870a1327fcd9f6039719835b'
NAMES = ('commands', 'first_task', 'first_target', 'nonhold', 'feedback',
         'nonhold_feedback', 'program', 'scores')
FINGERPRINTS = base.HASHES + tuple(k + '_sha256' for k in NAMES)
COLUMNS = (base.HEAD + base.CLOCKS + base.HASHES + ('model_ran', 'gate_pending', 'request_ms')
           + FINGERPRINTS[2:])
require = base.require


def pair_rows(rows, reference, *, same_render=True):
    """Keep the new clocks and both outcomes separate from the earlier trial."""
    require(len(rows) == len(reference)*2 == 30, 'Incomplete sample')
    pairs = []
    for i, previous in enumerate(reference):
        group = rows[2*i:2*i+2]
        require([r['order'] for r in group] == [1, 2], 'Bad acquisition order')
        a, b = sorted(group, key=lambda r: r['arm'])
        for r, prior in zip((a, b), previous):
            keys = ('task', 'episode', 'arm', 'order', 'cold')
            for key in keys + (('input_sha256',) if same_render else ()):
                require(r[key] == prior[key], f'Unmatched {key}')
            require(all(re.fullmatch('[0-9a-f]{64}', r[k]) for k in FINGERPRINTS),
                    'Malformed evidence digest')
            require(all(r[k] in (0, 1) for k in ('ranked', 'gate_pending', 'preview_consumed', 'success')),
                    'Bad flag')
            require(r['model_ran'] == 1 and r['ranked'] + r['gate_pending'] <= 1, 'Bad request')
            require(all(math.isfinite(r[k]) and r[k] > 0 for k in base.CLOCKS + ('request_ms',)),
                    'Invalid duration')
            require(r['decision_ms'] <= r['task_command_ms'] <= r[base.MOTION] <=
                    r[base.PROGRESS] <= 1000*r['full_s'], 'Invalid policy timing')
            require(r['model_ms'] <= r['request_ms'] + .2 and r['request_ms'] <= r['ready_ms'] + .2,
                    'Invalid model timing')
            require(not r['ranked'] or r['ready_ms'] <= r['decision_ms'], 'Premature ranking')
            require(0 <= r['holds'] < r['steps'] <= 300, 'Invalid step counts')
        require(not a['gate_pending'] and not a['preview_consumed'] and not b['holds'],
                'Misassigned intervention')
        require(a['input_sha256'] == b['input_sha256'], 'Different inputs')
        require(a['success'] == b['success'], 'Unexpected outcome change')
        if a['trace_sha256'] == b['trace_sha256']:
            require(all(a[k] == b[k] for k in ('steps', 'holds', 'commands_sha256', 'feedback_sha256',
                                                'first_task_sha256', 'nonhold_sha256')),
                    'Inconsistent trace digest')
        pairs.append((a, b))
    return pairs


def read_rows(path, expected_sha):
    raw = Path(path).read_bytes().replace(b'\r\n', b'\n')
    require(hashlib.sha256(raw).hexdigest() == expected_sha, 'Unexpected combined sample')
    reader = csv.DictReader(io.StringIO(raw.decode('ascii')))
    require(tuple(reader.fieldnames) == COLUMNS, 'Unexpected columns')
    rows = []
    for source in reader:
        row = {}
        for key, value in source.items():
            if key in FINGERPRINTS or key == 'arm':
                row[key] = value
            elif key in base.CLOCKS or key == 'request_ms':
                row[key] = float(value)
            else:
                require(value.isdigit(), f'Expected integer in {key}')
                row[key] = int(value)
        rows.append(row)
    return rows


def load(path=CSV):
    return pair_rows(read_rows(path, SHA256), base.load())


def summarize(group):
    report = base.summarize(group)
    report['matched'] = {
        name: sum(a[name + '_sha256'] == b[name + '_sha256'] for a, b in group)
        for name in ('input', 'trace') + NAMES
    }
    for i, arm in enumerate('AB'):
        for key in ('model_ran', 'gate_pending'):
            report[arm][key] = sum(p[i][key] for p in group)
        report[arm]['motion_within_100'] = sum(p[i][base.MOTION] <= 100 for p in group)
    return report


def analyze(pairs):
    groups = {'all': pairs}
    for task in base.TASKS:
        groups[f'goal_{task}'] = [p for p in pairs if p[0]['task'] == task]
    groups.update(both_warm=[p for p in pairs if not any(r['cold'] for r in p)],
                  A_first=[p for p in pairs if p[0]['order'] == 1],
                  B_first=[p for p in pairs if p[1]['order'] == 1])
    return {k: summarize(g) for k, g in groups.items()}


def overlap(pairs):
    prior = base.load()
    return {
        'same_inputs_all_four_runs': sum(len({r['input_sha256'] for r in p + q}) == 1
                                         for p, q in zip(pairs, prior)),
        'same_trace_as_reuse_only_run': {
            key: sum(p[i]['trace_sha256'] == q[i]['trace_sha256'] for p, q in zip(pairs, prior))
            for i, key in enumerate('AB')
        },
    }


def render_svg(pairs, *, upper_ms=175):
    """Use the shared paired plot and replace only the experiment annotations."""
    stats = summarize(pairs)
    ns = 'http://www.w3.org/2000/svg'
    ET.register_namespace('', ns)
    graph = ET.fromstring(base.render_svg(pairs, upper_ms=upper_ms))
    n = stats['n']
    same = stats['matched']
    delta = 1000*stats['paired_median_B_minus_A']['full_s']
    heading = 'Frame reuse + ready-only ranking'
    detail = (f"{same['input']}/{n} inputs matched. Commands matched in {same['commands']}/{n} pairs "
              f"and in {same['nonhold']}/{n} after removing holds.")
    model = (f"Rankings used   {stats['A']['ranked']} → {stats['B']['ranked']}     •     "
             f"Requests per setting   {stats['A']['model_ran']}     •     "
             f"Median paired episode change   {delta:+.1f} ms")
    graph.find(f'{{{ns}}}title').text = heading + ' on paired LIBERO Goal development starts'
    graph.find(f'{{{ns}}}desc').text = (
        'The dashed line marks 100 ms to first motion. Orange circles show control runs. '
        'Mint diamonds show the combined changes. ' + detail + ' ' + model)
    graph.set('height', '936')
    graph.set('viewBox', '0 0 1200 936')
    graph.find(f'{{{ns}}}rect').set('height', '936')
    panel = graph.find(f'{{{ns}}}g')

    def label(x, y):
        tag = panel.find(f"{{{ns}}}text[@x='{x}'][@y='{y}']")
        require(tag is not None, 'Shared chart template changed')
        return tag

    label(40, 43).text = 'AIRDIVE   /   LIBERO GOAL   /   DEVELOPMENT SAMPLE'
    label(40, 98).text = heading
    label(40, 98).set('font-size', '40')
    label(844, 91).text = 'A  Control'
    label(1016, 91).text = 'B  Combined'
    label(40, 817).text = detail
    label(40, 817).set('font-size', '22')
    label(40, 856).text = model
    foot = ET.SubElement(panel, f'{{{ns}}}text', {'x':'40', 'y':'895', 'font-size':'18', 'fill':'#a9bed0'})
    foot.text = 'On time means first motion within 100 ms and eventual success.  * Both runs failed on this start.'
    return ET.tostring(graph, encoding='unicode') + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--write-svg', action='store_true')
    flags.add_argument('--check-svg', action='store_true')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    pairs = load()
    if args.write_svg:
        SVG.write_bytes(render_svg(pairs).encode('utf-8'))
    if args.check_svg:
        require(render_svg(pairs) == SVG.read_text(encoding='utf-8'), 'Chart mismatch')
    groups = analyze(pairs)
    if args.json:
        print(json.dumps({'combined': groups, 'overlap_with_reuse_only': overlap(pairs)},
                         indent=2, allow_nan=False))
        return
    print('Combined development pairs    A -> B     Paired deltas are B minus A')
    print('Group       Pairs    Success   Ranked    P95 motion (ms)   Median full delta (ms)   Same commands')
    for name, g in groups.items():
        a, b = g['A'], g['B']
        print(f"{name:11} {g['n']:4}    {a['success']:2} -> {b['success']:2}    {a['ranked']} -> {b['ranked']}    "
              f"{a[base.MOTION]['p95']:6.2f} -> {b[base.MOTION]['p95']:6.2f}           "
              f"{1000*g['paired_median_B_minus_A']['full_s']:+8.2f}                 "
              f"{g['matched']['commands']:2}/{g['n']}")
    g = groups['all']
    fast = g[base.MOTION + '_and_success']['100']
    print(f"First motion within 100 ms and eventual success    {fast['A']}/{g['n']} -> {fast['B']}/{g['n']}")
    print(f"Requests per setting    {g['A']['model_ran']} and {g['B']['model_ran']}")
    print(f"Identical non-hold commands    {g['matched']['nonhold']}/{g['n']}")
    print(f"Same inputs across both experiments    {overlap(pairs)['same_inputs_all_four_runs']}/{g['n']}")


if __name__ == '__main__':
    main()
