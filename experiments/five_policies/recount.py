"""Recompute the published numbers of the five-policy study from the outcome of every episode. Python 3.10+, standard library only.

python3 recount.py               all numbers against published.tsv; exit code 1 if one disagrees
python3 recount.py --all         also print the numbers that agree
python3 recount.py --tsv FILE    write a claim-level comparison with unrounded estimates
python3 recount.py --split DIR   write trial.csv, counted.csv and rerun.csv for analysis/analysis.py and analysis/gate.py

Units are successes per 100 requests on held-out starts. A group is one task under one change (robot start or layout).
The intervals use the 10,000 draws of the sealed analysis: rng.py gives NumPy's random numbers in plain Python."""
import argparse
import csv
import gzip
import sys
from collections import Counter, defaultdict
from itertools import permutations
from math import hypot
from operator import mul
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rng import Generator  # noqa: E402

P = ('Pi0.5', 'OpenVLA-OFT-R', 'OpenVLA-OFT-S', 'X-VLA', 'SmolVLA')
STEPS = ('look', 'restart')
SUITES = ('libero_spatial', 'libero_object')
GROUPS = [(s, t, c) for s in SUITES for t in range(10) for c in ('robot', 'layout')]
TASK = [SUITES.index(s) * 10 + t for s, t, _ in GROUPS]
N, SEED = len(GROUPS), 20261229
PAIRS = list(permutations(range(5), 2))  # source, target


def mean(x):
    x = list(x)
    return sum(x) / len(x)


def percentile(x, q):
    x = sorted(x)
    k = (len(x) - 1) * q / 100
    i = int(k)
    return x[i] + (k - i) * (x[min(i + 1, len(x) - 1)] - x[i])


# ---- the records
def load():
    with gzip.open(HERE / 'episodes.csv.gz', 'rt', newline='', encoding='utf8') as f:
        R = list(csv.DictReader(f))
    for r in R:
        for k in ('success', 'steps', 'step_cost', 'variant_id', 'usual_limit', 'limit', 'restart_at', 'task'):
            r[k] = int(r[k])
        r['success_step'] = int(r['success_step']) if r['success_step'] else None
    return R


def check_rows(R):
    """The episodes are those of the sealed lists, and every row is possible."""
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions. Run without -O.")
    lists = HERE / "analysis" / "lists"
    key = lambda r: (r["suite"], r["variant_id"])
    with (lists / "development.csv").open(newline="", encoding="utf8") as f:
        dev = list(csv.DictReader(f))
    assert len(dev) == len({key(r) for r in dev}) == 80
    assert Counter(r["in_trial"] for r in dev) == {"1": 48, "0": 32}
    want = {}
    for phase, count in (('trial', 720), ('counted', 10800), ('rerun', 200)):
        with open(HERE / f'analysis/lists/{phase}.csv', newline='', encoding='utf8') as f:
            planned = list(csv.DictReader(f))
        assert len(planned) == (600 if phase == "rerun" else count)
        assert all(r["phase"] == phase for r in planned)
        if phase == "trial":
            assert {key(r) for r in planned} == {key(r) for r in dev if r["in_trial"] == "1"}
        elif phase == "counted":
            assert not {key(r) for r in planned} & {key(r) for r in dev}
            assert len({key(r) for r in planned}) == 720
            sizes = Counter((r["policy"], r["suite"], int(r["task"]), r["category"],
                             r["branch"], r["half"]) for r in planned)
            assert sizes == {(p, *g, b, h): n for p in P for g in GROUPS for b in ("none", *STEPS)
                             for h, n in (("calibration", 8), ("heldout", 10))}
        else:
            # Only the first block was run. The other 400 are plans, never imputed outcomes.
            assert [r["branch"] for r in planned] == [b for b in ("none", *STEPS) for _ in range(200)]
        L = planned[:count]
        assert len(L) == count
        want.update((r['eid'], r) for r in L)
    assert len(R) == len(want) == 11720 and {r['eid'] for r in R} == set(want)
    by = {r['eid']: r for r in R}
    for r in R:
        assert all(str(r[k]) == want[r['eid']][k] for k in r if k in want[r['eid']]), r['eid']
        assert r['success'] in (0, 1) and r['attempt'] == '1' and 0 < r['steps'] <= r['limit']
        assert r['success_step'] == r['steps'] if r['success'] else r['success_step'] is None and r['steps'] == r['limit']
        if r['branch'] == 'none':
            assert not r['step_cost']
        else:
            a = by[r['eid'].replace(f"-{r['branch']}-", '-none-')]
            assert (a['state_hash'], a['scene_hash']) == (r['state_hash'], r['scene_hash'])  # same start in every branch
            if r['branch'] == 'restart' and min(a['steps'], r['steps']) <= r['restart_at']:
                assert (a['success_step'], a['steps']) == (r['success_step'], r['steps'])    # solved before the restart
    starts = defaultdict(set)
    for r in R:
        starts[r['phase'] == 'rerun', r['suite'], r['variant_id']].add((r['state_hash'], r['scene_hash']))
    assert all(len(v) == 1 for v in starts.values())     # one physical start for all policies and branches
    with (HERE / "policy" / "weights.tsv").open(encoding="utf8", newline="") as f:
        hashes = {r["policy"]: r["hash_in_the_records"] for r in csv.DictReader(f, delimiter="\t")}
    assert set(hashes) == set(P) and all(r["weights_hash"] == hashes[r["policy"]] for r in R)
    assert all(r[k] for r in R for k in ("state_hash", "scene_hash", "weights_hash"))
    return want


# ---- schedules, value and loss
def schedule(net, k=10):
    """The k groups with the highest net count, none at or below 0. Groups tied for the last places share them. k None: every positive group."""
    if k is None or k >= len(net):
        return [float(x > 0) for x in net]
    cut = sorted(net, reverse=True)[k - 1]
    if cut <= 0:
        return [float(x > 0) for x in net]
    above, tied = sum(x > cut for x in net), sum(x == cut for x in net)
    return [1. if x > cut else (k - above) / tied if x == cut else 0. for x in net]


def add(rows):
    return [sum(x) for x in zip(*rows)]


def average(rows):
    rows = list(rows)
    return [sum(x) / len(rows) for x in zip(*rows)]


def gain(g, s, r):
    """Per group: what policy gains g win with schedule s instead of r (a schedule or one share for all groups)."""
    r = r if isinstance(r, list) else [r] * N
    return [a * (b - c) for a, b, c in zip(g, s, r)]


def value(g, S, share=.25, who=range(5)):
    return average(gain(g[b], S[b], share[b] if isinstance(share, list) else share) for b in who)


def loss(g, S, pairs=PAIRS):
    return average(gain(g[b], S[b], S[a]) for a, b in pairs)


class Interval:
    """Mean over groups with percentiles over 10,000 draws of the 20 tasks. Both changes of a task stay together."""
    def __init__(self):
        rng, self.count = Generator(SEED), []
        for _ in range(10000):
            c = [0] * 20
            for t in rng.integers(20, 20):
                c[t] += 1
            self.count.append(c)

    def __call__(self, x, keep=None, tails=(2.5, 97.5)):
        keep = [True] * N if keep is None else keep
        total, size = [0.] * 20, [0] * 20
        for v, t, k in zip(x, TASK, keep):
            if k:
                total[t] += v
                size[t] += 1
        draws = [100 * sum(map(mul, c, total)) / n for c in self.count if (n := sum(map(mul, c, size)))]
        return 100 * sum(total) / sum(size), percentile(draws, tails[0]), percentile(draws, tails[1])


def rank_correlation(x, y):
    def ranks(v):
        return [sum(b < a for b in v) + (sum(b == a for b in v) - 1) / 2 for a in v]
    x, y = ranks(x), ranks(y)
    a, b = mean(x), mean(y)
    cov = sum((p - a) * (q - b) for p, q in zip(x, y))
    return cov / (sum((p - a) ** 2 for p in x) * sum((q - b) ** 2 for q in y)) ** .5


# ---- all numbers
def compute(R):
    out, ci, order = {}, Interval(), {}
    count = [r for r in R if r['phase'] == 'counted']
    with open(HERE / 'analysis/lists/counted.csv', newline='', encoding='utf8') as f:
        for r in csv.DictReader(f):                      # the order of the starts in the list matters when starts are redrawn
            order.setdefault((r['suite'], int(r['task']), r['category'], r['half']), {}).setdefault(int(r['variant_id']))
    cell = {(r['policy'], r['branch'], r['suite'], r['variant_id']): r for r in count}

    def table(branch, half, short=False):
        """policy x group x start: solved; short: solved within the usual limit."""
        def ok(r):
            return int(r['success'] and (not short or r['success_step'] <= r['usual_limit']))
        return [[[ok(cell[p, branch, g[0], v]) for v in order[(*g, half)]] for g in GROUPS] for p in P]

    def differences(a, b):
        return [[[y - x for x, y in zip(u, v)] for u, v in zip(p, q)] for p, q in zip(a, b)]

    solved = {(b, h, u): table(b, h, u) for b in ('none', *STEPS) for h in ('calibration', 'heldout') for u in (False, True)}
    total = {(b, u, j): sum(map(sum, solved[b, 'heldout', u][j])) for b in ('none', *STEPS) for u in (False, True) for j in range(5)}
    out['episodes counted'] = len(count)
    out['episodes trial'] = sum(r['phase'] == 'trial' for r in R)
    out['groups'] = len({r['group'] for r in count})
    rng_equal = Generator(1)
    category = {c: [g[2] == c for g in GROUPS] for c in ('robot', 'layout')}
    suite = {s: [g[0] == s for g in GROUPS] for s in SUITES}
    relatives = ({1}, {0, 2}, {1}, set(), set())

    for j, p in enumerate(P):
        out[f'never {p}'] = total['none', False, j]
        out[f'never, usual limit {p}'] = total['none', True, j]
        out[f'never rate {p}'] = total['none', False, j] / 4

    for s in STEPS:
        def put(name, x):
            out[f'{s}: {name}'] = x
        cal = differences(solved['none', 'calibration', False], solved[s, 'calibration', False])
        held = differences(solved['none', 'heldout', False], solved[s, 'heldout', False])
        net = [[sum(x) for x in p] for p in cal]
        g = [[mean(x) for x in p] for p in held]
        S = [schedule(x) for x in net]

        # counts
        rescued = [sum(x > 0 for q in p for x in q) for p in held]
        broken = [sum(x < 0 for q in p for x in q) for p in held]
        for j, p in enumerate(P):
            put(f'always {p}', total[s, False, j])
            put(f'rescued {p}', rescued[j])
            put(f'broken {p}', broken[j])
            put(f'always, usual limit {p}', total[s, True, j])
            put(f'places {p}', round(sum(S[j]), 9))
        put('rescued', sum(rescued))
        put('broken', sum(broken))
        put('lower than never at the usual limits, policies', sum(total[s, True, j] < total['none', True, j] for j in range(5)))
        cost = [r['step_cost'] for r in count if r['branch'] == s and r['half'] == 'heldout' and r['step_cost']]
        put('control steps', mean(cost))
        base = cell
        late = [r for r in count if r['branch'] == s and r['half'] == 'heldout' and r['success']
                and not base[r['policy'], 'none', r['suite'], r['variant_id']]['success']]
        put('rescues after the usual limit', sum(r['success_step'] > r['usual_limit'] for r in late))

        # value and loss
        v, x = value(g, S), loss(g, S)
        put('value', ci(v))
        put('loss', ci(x))
        put('value, 97.5% interval', ci(v, tails=(1.25, 98.75)))
        put('loss, 97.5% interval', ci(x, tails=(1.25, 98.75)))
        put('borrowed schedule over an even spread', ci(gain([1.] * N, v, x)))
        source = {}
        for j, p in enumerate(P):
            put(f'value {p}', ci(gain(g[j], S[j], .25)))
            put(f'loss as user {p}', ci(loss(g, S, [q for q in PAIRS if q[1] == j])))
            source[p] = ci(loss(g, S, [q for q in PAIRS if q[0] == j]))
            put(f'loss as source {p}', source[p])
        put('sources with a loss interval above zero', ' '.join(p for p in P if source[p][1] > 0))
        put('without X-VLA', ci(loss(g, S, [q for q in PAIRS if 3 not in q])))
        put('different sources of weights', ci(loss(g, S, [q for q in PAIRS if set(q) != {0, 1}])))
        put('Pi0.5 and OpenVLA-OFT-R only', ci(loss(g, S, [(0, 1), (1, 0)])))
        put('robot start states', ci(x, category['robot']))
        put('object layouts', ci(x, category['layout']))
        put('Spatial tasks', ci(x, suite['libero_spatial']))
        put('Object tasks', ci(x, suite['libero_object']))
        inside = [[0.] * N for _ in P]
        for keep in category.values():
            index = [i for i in range(N) if keep[i]]
            for j in range(5):
                for i, w in zip(index, schedule([net[j][i] for i in index], 5)):
                    inside[j][i] = w
        put('schedules fitted inside one change, sources with a loss interval above zero',
            sum(ci(loss(g, inside, [q for q in PAIRS if q[0] == j]), keep)[1] > 0 for keep in category.values() for j in range(5)))
        for k in (5, 15, 20, None):
            put(f"at most {k} groups" if k else 'every group with a positive gain', ci(loss(g, [schedule(n, k) for n in net])))
        short = [[sum(z) for z in p] for p in differences(solved['none', 'calibration', True], solved[s, 'calibration', True])]
        put('usual limits', ci(loss([[mean(z) for z in p] for p in differences(solved['none', 'heldout', True], solved[s, 'heldout', True])],
                                    [schedule(n) for n in short])))
        put('always minus own', ci(average(gain(g[j], [1.] * N, S[j]) for j in range(5))))

        # pooled schedules
        def against(T, who=range(5)):
            """Loss of the schedules T against the own schedules."""
            return average(gain(g[j], S[j], T[j]) for j in who)

        def minus(a, b):
            return [p - q for p, q in zip(a, b)]
        five = [schedule(add(net))] * 5
        four = [schedule(add(net[a] for a in range(5) if a != j)) for j in range(5)]
        put('pool of all five, loss against own', ci(against(five)))
        put('pool of the other four, loss against own', ci(against(four)))
        put('pool of all five, value', ci(value(g, five)))
        put('pool of the other four, value', ci(value(g, four)))
        put('pool of the other four beats borrowing by', ci(minus(x, against(four))))
        far = [schedule(add(net[a] for a in range(5) if a != j and a not in relatives[j])) for j in range(5)]
        put('pool without relatives, loss against own', ci(against(far)))
        rest = (0, 1, 2, 4)
        three = {j: schedule(add(net[a] for a in rest if a != j)) for j in rest}
        put('without X-VLA the pool beats borrowing by',
            ci(minus(loss(g, S, [q for q in PAIRS if 3 not in q]), average(gain(g[j], S[j], three[j]) for j in rest))))
        # Post hoc matched budget. Each donor contributes two paired starts, i.e. a
        # no-step and a corrected execution at each. The target is always excluded.
        # Preserve two archived sampling protocols and the order of their random draws.
        by_id = [sorted(range(8), key=lambda k: ids[k])
                 for ids in (list(order[(*group, 'calibration')]) for group in GROUPS)]
        for disjoint in (False, True):
            # The disjoint sensitivity resets seed 5 for each step. The independent
            # draws use one seed-1 stream across Look then Restart in list order.
            rng = Generator(5) if disjoint else rng_equal
            few = [[0.] * N for _ in P]
            distinct = 0
            for _ in range(400):
                for j in range(5):
                    donors = [a for a in range(5) if a != j]
                    n = [0] * N
                    if disjoint:
                        for i, indices in enumerate(by_id):
                            q = rng.permuted(8)
                            for k, a in enumerate(donors):
                                n[i] += cal[a][i][indices[q[2*k]]] + cal[a][i][indices[q[2*k+1]]]
                        distinct += 8 * N
                    else:
                        used = [set() for _ in range(N)]
                        for a in donors:
                            for i in range(N):
                                q = rng.permuted(8)
                                used[i].update(q[:2])
                                n[i] += cal[a][i][q[0]] + cal[a][i][q[1]]
                        distinct += sum(map(len, used))
                    # Rank pooled calibration counts before averaging schedules.
                    for i, w in enumerate(schedule(n)):
                        few[j][i] += w / 400
            prefix = 'disjoint pool' if disjoint else 'pool with eight starts per group'
            put(prefix + ' beats borrowing by', ci(minus(x, against(few))))
            put(prefix + ' loss against own', ci(against(few)))
            put(prefix + ' distinct starts', distinct / (400 * 5 * N))

        # other rankings, and the calibration starts drawn again
        failed = [schedule([8 - sum(z) for z in p]) for p in solved['none', 'calibration', False]]
        put('ranked by own failures, loss against own', ci(against(failed)))
        rng, redrawn, wide = Generator(SEED + 1), [], []
        for d in range(2000):
            pick = [rng.integers(8, 8) for _ in range(N)]
            Z = [schedule([sum(z[i] for i in q) for z, q in zip(p, pick)]) for p in cal]
            redrawn.append(100 * mean(against(Z)))
            c = ci.count[d]
            w = [c[t] for t in TASK]
            wide.append(100 * sum(map(mul, w, loss(g, Z))) / sum(w))
        put('same policy, calibration redrawn', (mean(redrawn), percentile(redrawn, 2.5), percentile(redrawn, 97.5)))
        put('loss, calibration redrawn too', (100 * mean(x), percentile(wide, 2.5), percentile(wide, 97.5)))

        # places that stay empty go to the groups with a net count of zero (only X-VLA with restart has any)
        filled = []
        for n, own in zip(net, S):
            left, zero = 10 - sum(own), sum(v == 0 for v in n)
            filled.append([min(1., left / zero) if v == 0 and left > 1e-9 else w for v, w in zip(n, own)])
        put('empty places filled, loss as source X-VLA', ci(loss(g, filled, [q for q in PAIRS if q[0] == 3])))
        put('empty places filled, loss', ci(loss(g, filled)))

        # past gains against held-out losses
        past = [100 * sum(gain(net[b], S[b], S[a])) / (8 * N) for a, b in PAIRS]
        real = [100 * mean(gain(g[b], S[b], S[a])) for a, b in PAIRS]
        put('predicted loss', mean(past))
        put('rank correlation of predicted and held-out loss', rank_correlation(past, real))

        # the figure: successes per 100 with the schedule of each source, and with the pool of the other four
        for j, p in enumerate(P):
            score = lambda T: total['none', False, j] / 4 + 100 * mean(map(mul, g[j], T))
            for a, q in enumerate(P):
                put(f'score of {p} with the schedule of {q}', score(S[a]))
            put(f'score of {p} with the pooled schedule', score(four[j]))

    # the look's target
    for p in P:
        T = [r for r in count if r['branch'] == 'look' and r['policy'] == p]
        off = [hypot(float(r['target_x']) - float(r['true_x']), float(r['target_y']) - float(r['true_y'])) for r in T if r['look_found'] == '1']
        out[f'look: target within 3 cm {p}'] = sum(d <= .03 for d in off)
        out[f'look: starts {p}'] = len(T)

    # trial, repeats, original tasks
    first = {r['eid']: r for r in R if r['phase'] == 'trial'}
    met = 0
    for p in P:
        y = {b: {(r['suite'], r['variant_id']): r['success'] for r in first.values() if (r['policy'], r['branch']) == (p, b)} for b in ('none', *STEPS)}
        n, k = len(y['none']), sum(y['none'].values())
        met += .2 * n <= k <= .85 * n and any(sum(y[s][i] > y['none'][i] for i in y['none']) >= 5 for s in STEPS)
        out[f'trial: never {p}'] = 100 * k / n
        out['trial: starts'] = n
    out['trial: policies that meet the criterion'] = met
    again = [r for r in R if r['phase'] == 'rerun']
    out['repeats'] = len(again)
    out['repeats with another outcome'] = sum(r['success'] != first[r['eid'][:-1] + '0']['success'] for r in again)
    with open(HERE / 'original_libero.csv', newline='', encoding='utf8') as f:
        original = list(csv.DictReader(f))
    assert len(original) == len({(r['policy'], r['suite'], r['task'], r['start']) for r in original}) == 200
    assert Counter(r['policy'] for r in original) == dict(zip(P, [10, 10, 60, 60, 60]))
    assert all(r['success'] in ('0', '1') for r in original)
    for p in P[2:]:
        out[f'original tasks: solved of 60 {p}'] = sum(int(r['success']) for r in original if r['policy'] == p)
    return out


# ---- comparison
def show(x, digits):
    if isinstance(x, (str, int)):
        return str(x)
    if isinstance(x, tuple):
        return '{} [{}, {}]'.format(*(show(float(v), digits) for v in x))
    t = f'{int(abs(x) * 10 ** digits + .5 + 1e-9) / 10 ** digits:.{digits}f}'   # halves away from zero, as printed in the paper
    return '-' + t if x < 0 and float(t) else t


def compare(out):
    with open(HERE / 'published.tsv', newline='', encoding='utf8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            x = out[r['number']]
            if isinstance(x, tuple) and '[' not in r['published']:
                x = x[0]                                 # the text gives the estimate without its interval
            digits = max(len(v.partition('.')[2].rstrip('],')) for v in r['published'].split())
            direct = show(x, digits)
            status = 'ok' if direct == r['published'] else 'NO'
            yield r['where'], r['number'], r['published'], direct, status


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--all', action='store_true')
    a.add_argument('--tsv')
    a.add_argument('--split')
    a = a.parse_args()
    R = load()
    want = check_rows(R)
    print('11,720 episodes: 720 trial, 10,800 counted, 200 repeats. They match the lists, and initial state and scene hashes agree across policies and branches.')
    if a.split:
        Path(a.split).mkdir(parents=True, exist_ok=True)
        for phase in ('trial', 'counted', 'rerun'):
            rows = [{**r, **want[r['eid']]} for r in R if r['phase'] == phase]
            with open(Path(a.split) / f'{phase}.csv', 'w', newline='', encoding='utf8') as f:
                w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
                w.writeheader()
                w.writerows(rows)
        print('written to', a.split)
        return 0
    out = compute(R)
    rows, place = list(compare(out)), None
    assert len(rows) == 207 and len({row[:2] for row in rows}) == len(rows)
    for step in STEPS:
        for metric in ("value", "loss", "without X-VLA", "pool of the other four, loss against own"):
            key = f"{step}: {metric}"
            print(f"  {key:<55} {show(out[key], 1)}")
        for pool in ("pool with eight starts per group", "disjoint pool"):
            n = out[f"{step}: {pool} distinct starts"]
            estimate = out[f"{step}: {pool} beats borrowing by"]
            print(f"  {step}: {pool} minus borrowing   {show(estimate, 2)}  ({n:.3f} distinct starts)")
    for where, number, published, have, ok in rows:
        if a.all or ok != 'ok':
            if where != place:
                print(f'\n{where}')
                place = where
            print(f"  {number:82} {published:>20} {have:>20}  {ok}")
    if a.tsv:
        with open(a.tsv, 'w', newline='', encoding='utf8') as f:
            w = csv.writer(f, delimiter='\t', lineterminator='\n')
            w.writerow(('claim', 'published', 'recomputed', 'ok', 'section', 'raw', 'lower', 'upper'))
            for where, n, p, h, ok in rows:
                x = out[n]
                raw = x if isinstance(x, tuple) else (x, "", "")
                w.writerow((n, p, h, ok, where, *raw))
    bad = sum(r[-1] == 'NO' for r in rows)
    places = len({r[0] for r in rows})
    print(f'{len(rows) - bad} of {len(rows)} reported entries across {places} sections agree.')
    return int(bad > 0)


if __name__ == '__main__':
    raise SystemExit(main())
