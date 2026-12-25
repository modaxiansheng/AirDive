"""python3 check.py : tests the theorems of the paper by brute force on small cases, then recomputes the
transfer losses between Vision and Geometry from outcomes.csv. Standard library, under a minute."""
import csv
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import schedules as S

# Theorem 1: the closed form equals the largest loss over all caps and all source optima
pairs = 0
for n in range(1, 5):
    for s in product((-1, 0, 1), repeat=n):
        for t in product((-1, 0, 1), repeat=n):
            assert S.worst_loss(s, t) == max(S.transfer_loss(s, t, b) for b in range(n + 1))
            both = all(S.transfer_loss(s, t, b) == 0 == S.transfer_loss(t, s, b) for b in range(n + 1))
            assert both == S.always_share(s, t); pairs += 1
print("Theorem 1:", pairs, "pairs of policies agree with the closed form")


# Theorem 2: the audit is right, and it needs at most n/b times the smallest certificate when sharing is possible
def certificate(src, y, z, b):
    n, m = len(src), len(y); cells = [(t, i) for t in range(m) for i in range(n)]
    def common(w): return set(S.shared([src] + [S.increments(y[t], w[t]) for t in range(m)], b))
    now = common(z)
    for k in range(len(cells) + 1):
        for R in combinations(cells, k):
            free = [c for c in cells if c not in R]; ok = [q for q in now if all((t, i) in R for t in range(m) for i in q)]
            for bits in product((0, 1), repeat=len(free)):
                if not ok: break
                w = [list(r) for r in z]
                for (t, i), v in zip(free, bits): w[t][i] = v
                good = common(w); ok = [q for q in ok if q in good]
            if ok: return k


records = exact = 0
for n, m in ((1, 1), (1, 2), (2, 1), (3, 1), (2, 2)):
    for b in range(1, n + 1):
        for src in product((-1, 0, 1), repeat=n):
            for yy in product((0, 1), repeat=n * m):
                y = [yy[t * n:t * n + n] for t in range(m)]
                for zz in product((0, 1), repeat=n * m):
                    z = [zz[t * n:t * n + n] for t in range(m)]; inc = [src] + [S.increments(p, q) for p, q in zip(y, z)]
                    can, asked = S.audit(src, y, lambda t, i: z[t][i], b); assert can == bool(S.shared(inc, b)); records += 1
                    if can:
                        c = certificate(src, y, z, b); assert len(asked) * b <= n * c
                        if all(len(S.gains(v)) < b for v in inc): assert len(asked) == c; exact += 1
print("Theorem 2:", records, "complete records decided correctly;", exact, "of them with the fewest possible trials")

# Theorem 3: both policies can win for every way to fill the gaps exactly when L(z+) < M < U(z-)
cases = 0
for n in range(1, 5):
    for k in range(n + 1):
        for src in product((-1, 0, 1), repeat=n):
            for y in product((0, 1), repeat=n):
                for z in product((0, 1, None), repeat=n):
                    lo0, lo1, hi0, hi1 = S.rival_range(src, y, z, k); gaps = [i for i, q in enumerate(z) if q is None]; full = []
                    for bits in product((0, 1), repeat=len(gaps)):
                        w = list(z)
                        for i, v in zip(gaps, bits): w[i] = v
                        full.append(S.rival_range(src, y, w, k))
                    for M in range(n + 1):
                        assert (lo1 < M < hi0) == all(r[0] < M < r[2] for r in full); cases += 1
print("Theorem 3:", cases, "partial records agree")

# The study in the paper: 12 blocks of four requests
D = {}
for r in csv.DictReader(open(Path(__file__).with_name("outcomes.csv"))): D[r["policy"], r["block"]] = [tuple(map(int, r[c])) for c in ("first", "overhead")]
blocks = sorted({b for _, b in D})
for a, t in (("Vision", "Geometry"), ("Geometry", "Vision")):
    worst, some = [], []
    for b in range(1, 5):
        total, zero = 0, F(1)
        for q in blocks:
            s, g = S.increments(*D[a, q]), S.increments(*D[t, q]); L = [min(b, len(S.gains(g))) - S.value(g, x) for x in S.optimal(s, b)]
            total += max(L); zero *= F(L.count(0), len(L))
        worst.append(total); some.append(round(float(1 - zero), 3))
    print(f"{a} -> {t}: worst total loss at caps 1 to 4", worst, "| chance that a random tied optimum loses at least one", some)
    assert worst == ([3, 4, 6, 6] if a == "Vision" else [2, 2, 0, 0])
