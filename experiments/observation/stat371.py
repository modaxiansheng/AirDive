"""Unchanged paired-contrast procedures from P0-367."""
import math
from collections import Counter
from functools import lru_cache
def require(condition, reason):
    if not condition:
        raise ValueError(str(reason))


def _lower(k,n,beta):
    """Lower Chernoff limit for the mean of n independent binary indicators."""
    if not k:
        return 0.
    if k == n:
        return math.exp(-beta)
    q = k/n
    lo, hi = 0.,q
    for _ in range(65):
        p = (lo+hi)/2
        d = q*math.log(q/p)+(1-q)*(math.log1p(-q)-math.log1p(-p))
        if d > beta:
            lo = p
        else:
            hi = p
    return lo


@lru_cache(None)
def limits(k,n,bound):
    # Two directions for 2*bound binary tail events, family error <= .05.
    beta = math.log(4*bound/.05)/n
    return _lower(k,n,beta), 1.-_lower(n-k,n,beta)


def sign_exact(diffs):
    """Two-sided sign randomization, conditional on observed magnitudes."""
    counts = {0:1}
    for v in diffs:
        if not v:
            continue
        tmp = Counter()
        for t,w in counts.items():
            tmp[t+abs(v)] += w
            tmp[t-abs(v)] += w
        counts = tmp
    cutoff = abs(sum(diffs))
    return sum(w for t,w in counts.items() if abs(t)>=cutoff)/sum(counts.values())


def stats(values,bound=1):
    d = [x for x in values if x is not None]
    n = len(d)
    require(bound in (1,2) and all(isinstance(x,int) and abs(x)<=bound for x in d), 'invalid contrast')
    out = dict(n=n, missing=len(values)-n, gain=sum(x>0 for x in d), loss=sum(x<0 for x in d),
               tied=d.count(0), net=sum(d), diff=None, lo95=None, hi95=None, exact_p=None)
    if bound==2:
        out.update(plus_two=d.count(2),minus_two=d.count(-2))
    if n:
        # E[D] = sum_k P(D >= k) - sum_k P(D <= -k), 1 <= k <= bound.
        lo = hi = 0.
        for k in range(1,bound+1):
            lp,up = limits(sum(x>=k for x in d),n,bound)
            lm,um = limits(sum(x<=-k for x in d),n,bound)
            lo += lp-um
            hi += up-lm
        out.update(diff=sum(d)/n,lo95=max(-bound,lo),hi95=min(bound,hi),exact_p=sign_exact(d))
        require(out['lo95'] <= out['diff'] <= out['hi95'] and lo<hi, out)
    return out


