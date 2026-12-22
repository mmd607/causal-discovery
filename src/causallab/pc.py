"""The PC algorithm (Spirtes & Glymour), order-independent "stable" version (Colombo & Maathuis 2014)."""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy.stats import norm

from .graphs import d_separated, meek


def fisher_z(X, alpha=0.01):
    """Conditional independence test by partial correlation. Returns f(i, j, S) -> True when judged independent."""
    n, C, crit = len(X), np.corrcoef(X.T), norm.ppf(1 - alpha / 2)

    def test(i, j, S):
        k = [i, j, *S]
        P = np.linalg.pinv(C[np.ix_(k, k)])
        r = np.clip(-P[0, 1] / math.sqrt(P[0, 0] * P[1, 1]), -0.9999999, 0.9999999)
        return math.sqrt(max(n - len(S) - 3, 1)) * abs(math.atanh(r)) < crit

    return test


def oracle(D):
    """Perfect answers read off the true graph: isolates the algorithm from sampling error."""
    return lambda i, j, S: d_separated(D, i, j, S)


def pc(d, independent):
    A = ~np.eye(d, dtype=bool)
    sep, level = {}, 0
    while any(A[i].sum() - 1 >= level for i in range(d)):
        N = A.copy()                                                       # neighbours are frozen within a level
        for i, j in combinations(range(d), 2):
            if not A[i, j]:
                continue
            for a, b in ((i, j), (j, i)):
                nb = [k for k in np.nonzero(N[a])[0] if k != b]
                S = next((S for S in combinations(nb, level) if independent(a, b, S)), None)
                if S is not None:
                    A[i, j] = A[j, i] = False
                    sep[i, j] = set(S)
                    break
        level += 1
    G = A.copy()
    for k in range(d):
        for i, j in combinations(np.nonzero(A[k])[0], 2):
            if not A[i, j] and k not in sep[i, j]:                          # i -> k <- j; earlier arrows win conflicts
                if G[i, k] and G[j, k]:
                    G[k, i] = G[k, j] = False
    return meek(G)
