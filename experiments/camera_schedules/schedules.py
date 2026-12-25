"""When can two robot policies share a camera schedule?

One request i has a first-view outcome y[i] and an overhead outcome z[i], both 0 or 1.
Its increment is z[i] - y[i]: 1 is a gain, -1 a loss, 0 no change.
A schedule is a set of at most b requests that receive the extra view.
Standard library only. Set enumeration keeps the code short, so use it on blocks of up to about 15 requests.
"""
from itertools import combinations, product


def increments(y, z): return tuple(b - a for a, b in zip(y, z))
def gains(v): return {i for i, x in enumerate(v) if x > 0}
def losses(v): return {i for i, x in enumerate(v) if x < 0}
def value(v, S): return sum(v[i] for i in S)
def schedules(n, b): return [frozenset(c) for k in range(b + 1) for c in combinations(range(n), k)]


def optimal(v, b):
    """All schedules with at most b views that are best for increments v."""
    best = min(b, len(gains(v)))
    return [S for S in schedules(len(v), b) if value(v, S) == best]


def shared(policies, b):
    """Schedules that are optimal for every policy at cap b. An empty list means they cannot share."""
    return [S for S in optimal(policies[0], b) if all(value(v, S) == min(b, len(gains(v))) for v in policies[1:])]


def transfer_loss(s, t, b):
    """Largest loss of target t over all schedules that are optimal for source s at cap b."""
    return min(b, len(gains(t))) - min(value(t, S) for S in optimal(s, b))


def worst_loss(s, t):
    """Closed form of the largest transfer loss over every cap (Theorem 1 of the paper)."""
    Ps, Pt, Ls, Lt = gains(s), gains(t), losses(s), losses(t)
    return max(min(len(Ps - Pt), len(Pt)) + len(Ps & Lt), len(Pt - Ps) + len(Lt - Ls))


def always_share(s, t):
    """True exactly when every optimum transfers both ways at every cap."""
    return gains(s) == gains(t) and losses(s) == losses(t)


def _proofs(source, first, b):
    """Every minimal list of target overhead outcomes that proves some schedule optimal for all targets.

    A target has either no failure left outside the schedule that a view could rescue, or b gains inside it.
    """
    n, out = len(source), []
    for S in optimal(source, b):
        choices = []
        for t, y in enumerate(first):
            read = {(t, i): (1 if y[i] else None) for i in S}   # None: read it, either answer is fine
            read.update({(t, i): 0 for i in range(n) if i not in S and not y[i]})
            options = [read]
            if len(S) == b and not any(y[i] for i in S): options.append({(t, i): 1 for i in S})
            choices.append(options)
        for k, parts in enumerate(product(*choices)):
            out.append(({e: v for p in parts for e, v in p.items()}, (-len(S), tuple(sorted(S)), k)))
    return out


def audit(source, first, reveal, b):
    """Test sharing without running every trial.

    source: increments of the source policy. first[t][i]: known first-view outcome of target t on request i.
    reveal(t, i) runs one overhead trial and returns 0 or 1. Returns (can share, trials in the order asked).
    First ask what every remaining proof needs, successes first. Otherwise follow the proof with the fewest
    unread entries, failures first.
    """
    proofs, known, asked = _proofs(source, first, b), {}, []
    while True:
        proofs = [(p, k) for p, k in proofs if all(v is None or e not in known or known[e] == v for e, v in p.items())]
        if not proofs: return False, asked
        if any(all(e in known for e in p) for p, _ in proofs): return True, asked
        head = proofs[0][0]
        need = [e for e, v in head.items() if v is not None and e not in known and all(p.get(e) == v and e in p for p, _ in proofs)]
        if need: e = min(need, key=lambda e: (first[e[0]][e[1]] == 0, e))
        else:
            p, _ = min(proofs, key=lambda q: (sum(e not in known for e in q[0]), q[1]))
            e = min((e for e in p if e not in known), key=lambda e: (first[e[0]][e[1]], e))
        known[e] = reveal(*e); asked.append(e)


def rival_range(source, y, z, views):
    """Lowest and highest rival score over the source-optimal schedules with exactly this many views.

    z[i] may be None for a trial that was not run. The result is (L(z-), L(z+), U(z-), U(z+)), where - fills
    every gap with a failure and + with a success. With M the reference score, each policy wins under some
    tied schedule for every way to fill the gaps exactly when L(z+) < M < U(z-) (Theorem 3).
    """
    sets = [frozenset(c) for c in combinations(range(len(source)), views)]
    best = max(value(source, S) for S in sets); sets = [S for S in sets if value(source, S) == best]
    out = []
    for fill in (0, 1):
        w = [fill if q is None else q for q in z]
        s = [sum(w[i] if i in S else y[i] for i in range(len(y))) for S in sets]; out.append((min(s), max(s)))
    return out[0][0], out[1][0], out[0][1], out[1][1]
