"""Score-based search with the Gaussian BIC: greedy hill climbing, and the exact global optimum by dynamic programming."""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from .graphs import order, random_dag


class BIC:
    """Decomposable local score, cached: log-likelihood of node j given parents, minus log(n)/2 per parent."""

    def __init__(self, X):
        self.n, self.d = X.shape
        self.S = np.cov(X.T, bias=True)
        self.cache = {}

    def __call__(self, j, pa):
        key = (j, frozenset(pa))
        if key not in self.cache:
            p = sorted(key[1])
            v = self.S[j, j]
            if p:
                v = v - self.S[j, p] @ np.linalg.solve(self.S[np.ix_(p, p)], self.S[p, j])
            self.cache[key] = -0.5 * self.n * math.log(max(v, 1e-12)) - 0.5 * math.log(self.n) * len(p)
        return self.cache[key]

    def graph(self, D):
        return sum(self(j, np.nonzero(D[:, j])[0].tolist()) for j in range(self.d))


def _reaches(D, a, b):
    seen, stack = set(), [a]
    while stack:
        n = stack.pop()
        if n == b:
            return True
        if n not in seen:
            seen.add(n)
            stack += np.nonzero(D[n])[0].tolist()
    return False


def hill_climb(X, D=None, s=None):
    """Best single-edge addition, deletion or reversal until nothing improves. Finds a local optimum."""
    s = s or BIC(X)
    d = s.d
    D = np.zeros((d, d), bool) if D is None else D.copy()
    while True:
        pa = [set(np.nonzero(D[:, j])[0].tolist()) for j in range(d)]
        moves = []
        for i in range(d):
            for j in range(d):
                if i == j:
                    continue
                if D[i, j]:
                    drop = s(j, pa[j] - {i}) - s(j, pa[j])
                    moves += [(drop, "del", i, j), (drop + s(i, pa[i] | {j}) - s(i, pa[i]), "rev", i, j)]
                elif not D[j, i]:
                    moves.append((s(j, pa[j] | {i}) - s(j, pa[j]), "add", i, j))
        for gain, kind, i, j in sorted(moves, reverse=True):
            if gain < 1e-9:
                return D
            if kind == "add" and _reaches(D, j, i):
                continue
            if kind == "rev":
                D[i, j] = False
                bad = _reaches(D, i, j)
                D[i, j] = True
                if bad:
                    continue
            D[i, j] = kind == "add"
            if kind == "rev":
                D[j, i] = True
            break
        else:
            return D


def hill_climb_restarts(X, restarts=50, seed=0):
    """The best of hill climbs from the empty graph and from random DAGs."""
    s, r = BIC(X), np.random.default_rng([977, seed])                    # a stream no data set is drawn from
    runs = [hill_climb(X, s=s)] + [hill_climb(X, random_dag(s.d, min(3, s.d - 1), r), s) for _ in range(restarts)]
    return max(runs, key=s.graph)


def exact(X):
    """The DAG with the highest BIC of all DAGs (Silander & Myllymaki 2006), O(d^2 2^d): feasible to about d = 15."""
    s = BIC(X)
    d = s.d
    N = 1 << d
    best = np.full((d, N), -np.inf)                                        # best[j, S]: best score of j with parents in S
    arg = np.zeros((d, N), dtype=np.int64)
    sets = np.arange(N)
    member = (sets[:, None] >> np.arange(d)) & 1
    size = member.sum(1)
    for k in range(d):
        idx = sets[size == k]
        P = np.array([np.nonzero(member[m])[0] for m in idx], dtype=int).reshape(len(idx), k)
        for j in range(d):
            ok = member[idx, j] == 0
            if not ok.any():
                continue
            p, m = P[ok], idx[ok]
            v = np.full(len(p), s.S[j, j])
            if k:
                b = s.S[p, j]
                v = v - (b * np.linalg.solve(s.S[p[:, :, None], p[:, None, :]], b[..., None])[..., 0]).sum(1)
            best[j, m] = -0.5 * s.n * np.log(np.maximum(v, 1e-12)) - 0.5 * math.log(s.n) * k
            arg[j, m] = m
    for i in range(d):                                                     # maximise over subsets, one element at a time
        with_i = sets[member[:, i] == 1]
        wo = with_i ^ (1 << i)
        up = best[:, wo] > best[:, with_i]
        best[:, with_i] = np.where(up, best[:, wo], best[:, with_i])
        arg[:, with_i] = np.where(up, arg[:, wo], arg[:, with_i])
    total, sink = np.full(N, -np.inf), np.zeros(N, dtype=int)
    total[0] = 0
    for k in range(1, d + 1):
        for m in sets[size == k]:
            js = np.nonzero(member[m])[0]
            r = m ^ (1 << js)
            v = total[r] + best[js, r]
            i = int(v.argmax())
            total[m], sink[m] = v[i], js[i]
    D, m = np.zeros((d, d), bool), N - 1
    while m:
        j = sink[m]
        m ^= 1 << int(j)
        D[:, j] = member[arg[j, m]] == 1
    return D


def from_order(X, seq):
    """Given a causal order, choose each node's parents among its predecessors by greedy BIC."""
    s, D = BIC(X), np.zeros((X.shape[1],) * 2, bool)
    for t, j in enumerate(seq):
        pa, cand = set(), set(int(v) for v in seq[:t])
        while True:
            opts = [(s(j, pa | {c}), pa | {c}) for c in cand - pa] + [(s(j, pa - {c}), pa - {c}) for c in pa]
            if not opts:
                break
            v, q = max(opts, key=lambda o: o[0])
            if v <= s(j, pa) + 1e-9:
                break
            pa = q
        D[list(pa), j] = True
    return D


def all_dags(d):
    """Every DAG on d nodes, for brute-force tests."""
    pairs = [(i, j) for i in range(d) for j in range(d) if i != j]
    for r in range(d * (d - 1) // 2 + 1):
        for e in combinations(pairs, r):
            D = np.zeros((d, d), bool)
            for i, j in e:
                D[i, j] = True
            if order(D) is not None:
                yield D
