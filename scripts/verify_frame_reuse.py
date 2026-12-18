"""Verify the LIBERO Goal same-frame reuse sample and regenerate the chart.

This is an audit of the released summaries. RGB-D frames, actuator commands
and simulator outputs are not included. The two fingerprints per row compare
like-for-like input and trajectory records within a pair. Each is SHA-256 of
sorted compact JSON over these upstream digest fields, in separate groups:

    input_sha, instruction_sha, normalized_sha, settled_state_sha, vision_sha
    command_record_sha, feedback_sha, trajectory_sha, native_sha

A runs without same-frame reuse. B enables it. The service starts once.
Cold marks its first episode. The one-time service load is excluded from the
reported clocks. First motion, task command and task progress are measured
from policy start. The full episode clock is reported separately in seconds.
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
from statistics import median
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / 'results/frame-reuse.csv'
SVG = ROOT / 'docs/frame-reuse.svg'
SHA256 = 'd146d2a98ebd79367f910ebfbede2463ca89bb97ac65f6963189ef19a0adf00b'
TASKS = (0, 3, 5)
STARTS = range(8, 13)
MOTION = 'first_motion_ms'
PROGRESS = 'task_progress_ms'
CLOCKS = (MOTION, PROGRESS, 'task_command_ms', 'decision_ms', 'model_ms', 'ready_ms', 'full_s')
HEAD = ('task', 'episode', 'arm', 'order', 'cold', 'preview_consumed', 'ranked',
        'holds', 'steps', 'success')
HASHES = ('input_sha256', 'trace_sha256')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path=CSV):
    raw = Path(path).read_bytes().replace(b'\r\n', b'\n')
    require(hashlib.sha256(raw).hexdigest() == SHA256, 'CSV checksum mismatch')
    reader = csv.DictReader(io.StringIO(raw.decode('ascii')))
    require(tuple(reader.fieldnames) == HEAD + CLOCKS + HASHES, 'Unexpected columns')
    rows = []
    for fields in reader:
        row = {'arm': fields['arm']}
        for key in HEAD:
            if key != 'arm':
                require(fields[key].isdigit(), f'Invalid value for {key}')
                row[key] = int(fields[key])
        for key in CLOCKS:
            row[key] = float(fields[key])
        for key in HASHES:
            row[key] = fields[key]
        rows.append(row)
    return pair_rows(rows)


def pair_rows(rows):
    """Require every planned pair in acquisition order, including failures."""
    schedule = [(t, e) for e in STARTS for t in TASKS]
    require(len(rows) == 2 * len(schedule), 'Incomplete or duplicated sample')
    pairs = []
    seen = {key: set() for key in HASHES}
    for i, (task, episode) in enumerate(schedule):
        batch = rows[2*i:2*i+2]
        for j, r in enumerate(batch):
            require((r['task'], r['episode'], r['arm'], r['order']) ==
                    (task, episode, 'AB'[(i + j) % 2], j + 1), 'Identity or order mismatch')
            require(r['cold'] == int(i == j == 0), 'Unexpected cold flag')
            require(all(r[k] in (0, 1) for k in ('success', 'ranked', 'preview_consumed')),
                    'Invalid binary value')
            require(r['arm'] == 'B' or not r['preview_consumed'], 'Control consumed preview')
            require(0 <= r['holds'] < r['steps'] <= 300, 'Inconsistent step count')
            require(all(math.isfinite(r[k]) and r[k] > 0 for k in CLOCKS), 'Invalid clock')
            require(r['decision_ms'] <= r['task_command_ms'] <= r[MOTION] <= r[PROGRESS]
                    <= 1000 * r['full_s'], 'Inconsistent timing')
        a, b = sorted(batch, key=lambda r: r['arm'])
        for key in HASHES:
            require(re.fullmatch('[0-9a-f]{64}', a[key]) and a[key] == b[key],
                    f'Unmatched {key}')
            require(a[key] not in seen[key], f'Repeated {key}')
            seen[key].add(a[key])
        for key in ('ranked', 'steps', 'holds', 'success'):
            require(a[key] == b[key], f'Different {key} in a matched trajectory')
        pairs.append((a, b))
    return pairs


def p95(values):
    """Linearly interpolate at 0.95 times the zero-based maximum rank."""
    x = sorted(values)
    t = .95 * (len(x) - 1)
    j = math.floor(t)
    return x[j] + (t - j) * (x[math.ceil(t)] - x[j])


def threshold(pairs, field, limit):
    def hit(r):
        return bool(r['success']) and r[field] <= limit
    return {
        'A': sum(hit(a) for a, b in pairs),
        'B': sum(hit(b) for a, b in pairs),
        'gained': sum(not hit(a) and hit(b) for a, b in pairs),
        'lost': sum(hit(a) and not hit(b) for a, b in pairs),
    }


def summarize(pairs):
    require(pairs, 'Empty stratum')
    report = {'n': len(pairs), 'B_faster': sum(b[MOTION] < a[MOTION] for a, b in pairs)}
    for column, arm in enumerate('AB'):
        rows = [pair[column] for pair in pairs]
        stats = {k: sum(row[k] for row in rows)
                 for k in ('success', 'holds', 'cold', 'preview_consumed', 'ranked')}
        for k in CLOCKS:
            values = [r[k] for r in rows]
            stats[k] = {'p50': median(values), 'p95': p95(values)}
        report[arm] = stats
    report['paired_median_B_minus_A'] = {
        k: median(b[k] - a[k] for a, b in pairs) for k in CLOCKS
    }
    for key in (MOTION, PROGRESS):
        report[key + '_and_success'] = {
            str(limit): threshold(pairs, key, limit) for limit in (50, 75, 100, 125, 150, 200, 500)
        }
    report['full_s_and_success'] = {
        str(limit): threshold(pairs, 'full_s', limit) for limit in (5, 10, 15, 20)
    }
    return report


def analyze(pairs):
    groups = {
        'all': pairs,
        'both_warm': [p for p in pairs if not any(r['cold'] for r in p)],
        'A_first': [p for p in pairs if p[0]['order'] == 1],
        'B_first': [p for p in pairs if p[1]['order'] == 1],
        'preview_consumed': [p for p in pairs if p[1]['preview_consumed']],
        'preview_not_consumed': [p for p in pairs if not p[1]['preview_consumed']],
    }
    for task in TASKS:
        groups[f'goal_{task}'] = [p for p in pairs if p[0]['task'] == task]
    return {label: summarize(group) for label, group in groups.items()}


def render_svg(pairs, *, upper_ms=175):
    stats = analyze(pairs)
    total = stats['all']
    n = total['n']
    hits = threshold(pairs, MOTION, 100)
    used = {b['task'] for a, b in pairs if b['preview_consumed']}
    gained = {b['task'] for a, b in pairs if b['success'] and b[MOTION] <= 100 < a[MOTION]}
    if len(used) == 1 and used == gained:
        finding = (f"Only Goal {next(iter(used))} reused the preview. "
                   f"All {hits['gained']} additional on-time successes came from this task.")
    else:
        finding = f"On-time successes increased by {hits['gained']} pairs and decreased by {hits['lost']}."
    orange, mint = '#ffad68', '#64e6c1'
    white, dim, grid = '#f0f5fa', '#a9bed0', '#2c4050'
    bg, panel = '#0d161f', '#13212d'
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="900" '
        'viewBox="0 0 1200 900" role="img" aria-labelledby="title desc">',
        '<title id="title">LIBERO Goal first motion with same-frame reuse</title>',
        '<desc id="desc">Each line compares the same start with and without reuse. '
        f'The dashed line marks 100 ms. {escape(finding)} '
        f'Both settings solved {total["A"]["success"]} of {n} starts.</desc>',
        f'<rect width="1200" height="900" rx="24" fill="{bg}"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, s, size=20, color=dim, weight=400, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')

    def line(x1, y1, x2, y2, color=grid, width=1, dash=False):
        pattern = ' stroke-dasharray="6 6"' if dash else ''
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                   f'stroke="{color}" stroke-width="{width}"{pattern}/>')

    def dot(x, y):
        out.append(f'<circle cx="{x}" cy="{y}" r="5.5" fill="{orange}"/>')

    def diamond(x, y):
        out.append(f'<path d="M{x} {y-7}l7 7-7 7-7-7Z" fill="{mint}"/>')

    def change(cx, y, a, b, size):
        text(cx-29, y, a, size, orange, 700, 'end')
        text(cx, y-1, '→', size, dim, 400, 'middle')
        text(cx+29, y, b, size, mint, 700)

    def xpos(t):
        require(25 <= t <= upper_ms, 'Value outside chart range')
        return round(221 + (t-25)*(633.0/(upper_ms-25)), 2)

    text(40, 43, 'AIRDIVE    /    LIBERO GOAL', 18, mint, 700)
    text(1160, 43, f'{n} paired starts    /    {len(TASKS)} tasks', 19, anchor='end')
    text(40, 98, 'First motion with same-frame reuse', 42, white, 700)
    dot(828, 84)
    text(844, 91, 'A  Control', 20, white)
    diamond(1000, 84)
    text(1016, 91, 'B  Reuse', 20, white)
    out.append(f'<rect x="37" y="125" width="1126" height="115" rx="15" fill="{panel}"/>')
    for x in (419, 803):
        line(x, 146, x, 219)
    for x, label in [(228, 'First motion P95 (ms)'), (611, 'Within 100 ms and successful'),
                     (983, 'Native success')]:
        text(x, 163, label, 20, dim, 400, 'middle')
    change(228, 211, *(f"{total[s][MOTION]['p95']:.2f}" for s in 'AB'), 37)
    change(611, 211, *(f'{hits[s]}/{n}' for s in 'AB'), 37)
    change(983, 211, *(f"{total[s]['success']}/{n}" for s in 'AB'), 37)

    text(42, 283, 'Task', 18)
    text(161, 283, 'Start', 18, anchor='middle')
    text(1017, 283, 'Median first motion (ms)', 19, anchor='middle')
    for ms in range(25, upper_ms+1, 25):
        x = xpos(ms)
        focus = ms == 100
        text(x, 283, f'{ms} ms' if focus else ms, 18,
             white if focus else dim, 700 if focus else 400, 'middle')
        line(x, 302, x, 774, '#a9bdca' if focus else grid, 2 if focus else 1, focus)
    line(878, 302, 878, 774)
    for i, task in enumerate(TASKS):
        top = 302 + i*157
        mid = top + 79
        line(40, top, 1160, top)
        group = [p for p in pairs if p[0]['task'] == task]
        block = stats[f'goal_{task}']
        text(42, mid+7, f'Goal {task}', 23, white, 700)
        change(1017, mid-5, *(f"{block[s][MOTION]['p50']:.2f}" for s in 'AB'), 27)
        fast = threshold(group, MOTION, 100)
        text(1017, mid+30, f"On time   {fast['A']}/{len(group)} → {fast['B']}/{len(group)}", 19,
             white if fast['gained'] else dim, 400, 'middle')
        for j, (a, b) in enumerate(group):
            y = top + 23 + 28*j
            label = str(a['episode']) + ('*' if not a['success'] else '')
            text(161, y+6, label, 18, dim, 400, 'middle')
            ax, bx = xpos(a[MOTION]), xpos(b[MOTION])
            out.append(f'<g data-task="{task}" data-start="{a["episode"]}"><title>'
                       f'Goal {task}, start {a["episode"]}. A {a[MOTION]:.2f} ms, '
                       f'B {b[MOTION]:.2f} ms. Both {"succeeded" if a["success"] else "failed"}.'
                       '</title>')
            line(ax, y-6, bx, y+6, '#7995a5', 2.5)
            dot(ax, y-6)
            diamond(bx, y+6)
            out.append('</g>')
    line(40, 773, 1160, 773)
    text(40, 817, finding, 23, white, 700)
    text(40, 856, 'On time means first motion within 100 ms and eventual success.  * Both runs failed on this start.', 19)
    out.append('</g></svg>')
    return '\n'.join(out) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check-svg', action='store_true', help='Compare the chart with the CSV')
    group.add_argument('--write-svg', action='store_true', help='Regenerate the chart')
    parser.add_argument('--json', action='store_true', help='Show all metrics and strata')
    args = parser.parse_args()
    pairs = load()
    if args.check_svg:
        require(SVG.read_text(encoding='utf-8') == render_svg(pairs), 'Chart mismatch')
    if args.write_svg:
        SVG.write_bytes(render_svg(pairs).encode('utf-8'))
    results = analyze(pairs)
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    print('Group                 n   Success     <=100 ms + win    Motion P95 ms     Paired median delta ms')
    for name, r in results.items():
        count = r[MOTION + '_and_success']['100']
        a, b = r['A'], r['B']
        print(f"{name:21} {r['n']:2}   {a['success']:2} -> {b['success']:2}      "
              f"{count['A']:2} -> {count['B']:2}          {a[MOTION]['p95']:6.2f} -> {b[MOTION]['p95']:6.2f}"
              f"     {r['paired_median_B_minus_A'][MOTION]:+7.2f}")


if __name__ == '__main__':
    main()
