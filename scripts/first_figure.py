"""Draw Figure 1 from the paper's CSV extracts and unmodified simulation frames.

Run from the project root with matplotlib installed:
    python3 scripts/first_figure.py figure1.png
The default input is docs/paper/AirDive-TR-sources.zip. To use its extracted
contents instead, append --source <directory>. Files are read locally.
"""
import argparse
import csv
import io
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def outcomes(read):
    def rows(name):
        return list(csv.DictReader(io.StringIO(read(name).decode('utf-8'))))

    rosters = []
    for key, ref in [('base', 'original'), ('pro', 'original'), ('plus', 'q4')]:
        records = rows('rosters/' + key + '.csv')
        delta = Counter()
        gains = losses = 0
        for r in records:
            diff = int(r['joint']) - int(r[ref])
            delta[r['suite'], int(r['task'][1:])] += diff
            gains += diff == 1
            losses += diff == -1
        if key != 'plus':
            assert not any(int(r['joint']) != int(r[ref]) for r in records if r['suite'] == 'Spatial')
        assert len(delta) == 40 and sum(delta.values()) == gains - losses
        rosters.append((len(records), sum(int(r['joint']) for r in records), gains, losses, delta))
    assert [x[:4] for x in rosters] == [(2000, 1905, 65, 3), (8000, 6483, 404, 3), (280, 164, 2, 65)]
    caps = [[int(r[k]) for k in ('scheduled', 'wins', 'unresolved')]
            for r in rows('incomplete/outcomes.csv')]
    assert len(caps) == 5 and list(map(sum, zip(*caps))) == [6300, 3844, 118]
    tasks = rows('k9tasks/tasks.csv')
    goal, = [r for r in tasks if r['suite'] == 'Goal' and r['task'] == '3']
    embo = rows('embo/match.csv')
    ext = []
    # Published counts from the EmboDive catalog as documented in embo/check.py.
    for base, published in [(True, 58), (False, 108)]:
        part = [r for r in embo if r['side'] == 'Joint' and (r['axis'] == 'Base') == base]
        ext.append((sum(int(r['joint']) for r in part), published, len(part)))
    for part in ([goal], tasks):
        ext.append(tuple(sum(int(r[key]) for r in part) for key in ('airdive', 'k9d', 'starts')))
    assert ext == [(73, 58, 80), (127, 108, 160), (176, 165, 200), (6483, 7511, 8000)]
    return rosters, caps, ext


def drawer_outcomes(read):
    """Recover both policies from the drawer records used in information/check.py."""
    def rows(path):
        return list(csv.DictReader(io.StringIO(read(path + '.csv').decode('utf-8'))))

    source = rows('overlap/pairs')
    pairs, missing = [], []
    for j, panel in enumerate(('pairedview', 'matcheddepth', 'rim', 'heldout'), 2):
        raw = rows(panel + '/trials')
        index = rows(panel + '/inputs') if panel == 'heldout' else [r for r in raw if r['mode'] == 'A']
        field = 'error_mm' if panel == 'heldout' else 'best_mm'
        for t in source:
            if int(t['study']) != j or t['first_n'] != '1' or float(t['original_mm']) <= 12:
                continue
            if t['condition'] not in (('full', 'local') if j == 2 else ('off', 'band')):
                continue
            x, = [r for r in index if r['condition'] == t['condition'] and r[field] == t['original_mm']]
            cell = [r for r in raw if (r['layout'], r['condition']) == (x['layout'], x['condition'])]
            if not any(r['sequence'] == 'add' for r in cell):
                missing.append((panel, x['layout'], x['condition']))
                continue
            a, = [r for r in cell if r['mode'] == 'A']
            ref, = {int(r['success']) for r in cell if r['sequence'] == 'refit'}
            d, = {(int(r['success']), int(r['stable'])) for r in cell if r['sequence'] == 'add'}
            actual = (int(a['success']), int(a['stable']))
            call = int(a['sequence'] == 'refit+add')
            assert call == 1 - ref and d[0] == actual[0] == 1
            pairs.append((t['first_image'], ref, call, d, actual))
    assert missing == [('heldout', '10', 'band')]
    sizes = Counter(row[0] for row in pairs)
    forced = [r[0] for r in pairs if r[2]]
    assert len(pairs) == 105 and len(sizes) == 53
    assert len(forced) == len(set(forced)) == 20 and all(sizes[f] == 2 for f in forced)
    stable = tuple(sum(r[k][1] for r in pairs) for k in (3, 4))
    assert stable == (91, 92)
    return len(pairs), len(forced), stable


def draw(read, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rosters, caps, ext = outcomes(read)
    w, h = 2888, 1366
    fig = plt.figure(figsize=(w / 72, h / 72), dpi=72, facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    ink, muted, rule = '#102d40', '#42586b', '#dbe4eb'
    green, rust, blue = '#00746c', '#b4461d', '#405e9a'
    font = 'DejaVu Sans'
    texts = []

    def text(x, y, label, size=40, color=ink, bold=False, align='left', limit=690):
        artist = ax.text(x, y, label, fontsize=size, fontfamily=font, color=color,
                         va='center', ha=align, weight='bold' if bold else 'normal')
        texts.append((artist, limit))

    def rect(x, y, width, height, color):
        ax.add_patch(Rectangle((x, y), width, height, linewidth=0, color=color))

    def photo(name, x, y, width):
        data = (ROOT / 'docs' / 'videos' / name).read_bytes() if name.endswith('.jpg') else read(name)
        pixels = plt.imread(io.BytesIO(data), format=name.split('.')[-1])
        height = width * pixels.shape[0] / pixels.shape[1]
        ax.imshow(pixels, extent=(x, x + width, y + height, y), aspect='auto',
                  interpolation='lanczos', zorder=1)

    names = ['LIBERO Base', 'LIBERO-PRO', 'LIBERO-Plus (dev)', 'RoboDojo']
    photos = [('between.jpg', 'stove.jpg'), ('outside-combined.jpg', 'packet-combined.jpg'),
              ('scene0.png', 'plus12.png'), ('head-0.png', 'wrist-0-right.png')]
    labels = ['Base · 80 starts', 'PRO · 160 starts', 'PRO · drawer (200)', 'PRO · all 8,000']
    top = 82
    for j, (title, frames) in enumerate(zip(names, photos)):
        x = 15 + 724 * j
        if j:
            rect(x - 17, 7, 3, 598, rule)
        text(x + 345, 37, title, 58, ink, True, 'center')
        for k, path in enumerate(frames):
            photo(path, x + k * 350, top, 340)
        if j < 3:
            n, won, plus, minus, delta = rosters[j]
            diff = 100 * (plus - minus) / n
            text(x, 484, f'{100 * won / n:.2f}%', 86, green, True, limit=372)
            text(x + 690, 486, f'{won:,}/{n:,}', 46, ink, True, 'right', 313)
            ref = 'Original' if j < 2 else 'Q4'
            text(x, 571, f'vs. {ref}', 43, muted, limit=327)
            text(x + 690, 571, f'{diff:+.2f} pp'.replace('-', '−'), 49,
                 green if diff > 0 else rust, True, 'right', 358)
        else:
            text(x + 345, 382, 'Head and wrist views', 40, muted, False, 'center')
            low = sum(a / n for n, a, b in caps) * 20
            high = sum((a + b) / n for n, a, b in caps) * 20
            text(x + 345, 484, f'{low:.2f}–{high:.2f}%', 73, blue, True, 'center')
            text(x + 345, 571, '118 of 6,300 unresolved', 46, muted, False, 'center')
    # Curves are expected values under an image budget. The single star is
    # the selective policy reconstructed from the executed branches.
    n, needed, stable = drawer_outcomes(read)
    base = n - needed
    rect(0, 614, w, 4, ink)
    rect(1525, 639, 3, 372, rule)
    text(18, 662, 'Expected native successes vs. overhead views', 46, ink, True, limit=1480)
    left, right, top, bottom = 120, 910, 733, 944

    def point(q, wins):
        return (left + (right - left) * q / 40, bottom - (bottom - top) * (wins - base) / needed)

    for score in (85, 95, 105):
        _, y = point(0, score)
        rect(left, y - 1.5, right - left, 3, rule)
        text(96, y, str(score), 42, muted, False, 'right', 95)
    for q in (0, 10, 20, 30, 40):
        x, _ = point(q, base)
        rect(x - 1.5, top, 3, bottom - top, rule)
        text(x, 986, str(q), 42, ink if q == 20 else muted, q == 20, 'center', 77)

    # The best primary-only policy can route at most half the critical sides
    # per expected view because each one has a visually identical partner.
    lines = [
        ('Full-info bound', green, '-', lambda q: base + min(q, needed)),
        ('Primary bound', blue, (0, (3, 1.4)), lambda q: base + min(q / 2, needed)),
        ('Uniform', '#788597', (0, (1, 1.1)), lambda q: base + q * needed / n),
    ]
    for j, (name, color, style, fn) in enumerate(lines):
        points = [point(q, fn(q)) for q in range(41)]
        ax.plot(*zip(*points), lw=9, color=color, linestyle=style, solid_capstyle='round')
        y = 812 + j * 77
        ax.plot([984, 1070], [y, y], color=color, lw=9, linestyle=style)
        text(1090, y, name, 42, color if j != 2 else muted, False, 'left', 426)
    px, py = point(needed, base + needed / 2)
    _, sy = point(needed, n)
    ax.plot([px, px], [sy, py], lw=4, color=ink, zorder=3)
    ax.plot(px, py, 'o', ms=23, mec=blue, mfc='white', mew=6, zorder=4)
    ax.plot([px, 1027], [sy, 735], linestyle='none', marker='*', markersize=54,
            mfc='#ffbf36', mec=ink, mew=2.5, zorder=5)
    text(px + 32, py + 27, '95', 42, blue, True, 'left', 86)
    text(1090, 735, 'AirDive (20, 105)', 43, ink, True, 'left', 423)

    gray = '#64788e'
    text(1566, 662, '105 drawer inputs', 46, ink, True, limit=520)
    for x, color, name in [(2160, gray, 'Direct'), (2490, green, 'Selective')]:
        rect(x, 642, 48, 38, color)
        text(x + 65, 662, name, 43, color, True, limit=303)
    for j, (label, values) in enumerate([('Overhead views', (n, needed)), ('Native successes', (n, n)),
                                         ('Stable placements', stable)]):
        y = 756 + 105 * j
        text(1566, y, label, 43, ink, limit=439)
        for k, (v, color) in enumerate(zip(values, (gray, green))):
            by = y - 22 + k * 44
            rect(2010, by - 15, 645, 30, '#e7edf1')
            rect(2010, by - 15, 645 * v / n, 30, color)
            number = f'{v}/{n}' if j == 1 else str(v)
            text(2868, by, number, 39, color if k else muted, True, 'right', 179)
    rect(0, 1030, w, 4, ink)
    text(15, 1085, 'Published comparisons', 47, ink, True, limit=714)
    rect(781, 1066, 50, 38, green)
    text(856, 1085, 'AirDive Joint', 43, green, True)
    rect(1275, 1066, 50, 38, '#64788e')
    text(1352, 1085, 'EmboDive (left) or K9D-v2 (right)', 43, muted, True, limit=1110)
    text(w - 18, 1085, 'Success, 0–100%', 40, muted, False, 'right', 400)
    for j, (name, (a, b, total)) in enumerate(zip(labels, ext)):
        x = 15 + 724 * j
        if j:
            rect(x - 17, 1137, 3, 224, rule)
        text(x + 345, 1168, name, 47, ink, True, 'center')
        for k, (v, color) in enumerate([(a, green), (b, '#64788e')]):
            y = 1252 + k * 74
            rect(x + 4, y - 20, 450, 40, '#e7edf1')
            rect(x + 4, y - 20, 450 * v / total, 40, color)
            text(x + 687, y, f'{100 * v / total:.2f}%', 45, green if k == 0 else muted, True, 'right', 223)
    fig.canvas.draw()
    for obj, limit in texts:
        box = obj.get_window_extent(fig.canvas.get_renderer())
        assert box.width <= limit and box.xmin >= 0 and box.xmax <= w, (obj.get_text(), box.width, limit)
    fig.savefig(output, dpi=72, metadata={'Software': 'AirDive'})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source', type=Path, default=ROOT / 'docs/paper/AirDive-TR-sources.zip')
    args = parser.parse_args()
    if args.source.is_dir():
        draw(lambda name: (args.source / name).read_bytes(), args.output)
    else:
        with ZipFile(args.source) as archive:
            draw(archive.read, args.output)
