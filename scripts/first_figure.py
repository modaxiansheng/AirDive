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
            rect(x - 17, 7, 3, 1004, rule)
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
            rect(x, 619, 690, 3, rule)
            text(x, 675, f'{plus} gains', 47, green, True, limit=345)
            text(x + 690, 675, f'{minus} losses', 47, rust, True, 'right', 343)
            for r, suite in enumerate(('Spatial', 'Object', 'Goal', 'Long')):
                y = 735 + r * 68
                text(x, y + 26, suite, 41, muted, limit=170)
                for c in range(10):
                    d = delta[suite, c + 1]
                    xp = x + 184 + c * 51
                    rect(xp, y, 46, 52, green if d > 0 else rust if d < 0 else '#e1e8ed')
                    if d:
                        text(xp + 23, y + 24, '+' if d > 0 else '−', 40, 'white', True, 'center', 44)
        else:
            text(x + 345, 382, 'Head and wrist views', 40, muted, False, 'center')
            low = sum(a / n for n, a, b in caps) * 20
            high = sum((a + b) / n for n, a, b in caps) * 20
            text(x + 345, 484, f'{low:.2f}–{high:.2f}%', 73, blue, True, 'center')
            text(x + 345, 571, '118 of 6,300 unresolved', 46, muted, False, 'center')
            rect(x, 619, 690, 3, rule)
            for r, (name, (n, a, b)) in enumerate(zip(('Generalization', 'Long horizon', 'Memory', 'Open', 'Precision'), caps)):
                y = 672 + 75 * r
                text(x, y, name, 39, muted, limit=298)
                rect(x + 306, y - 15, 370, 30, '#e1e8ed')
                rect(x + 306, y - 15, 370 * a / n, 30, blue)
                rect(x + 306 + 370 * a / n, y - 15, 370 * b / n, 30, '#eaa846')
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
