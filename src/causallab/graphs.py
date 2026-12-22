"""Graphs as boolean matrices: G[i, j] is an arrow i -> j; G[i, j] and G[j, i] together are an undirected edge.

Observational data can only identify a DAG up to its Markov equivalence class (same skeleton, same v-structures), drawn
as a CPDAG whose undirected edges are the ones no amount of data can orient.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


def random_dag(d, degree, rng):
    """Erdos-Renyi DAG with the given expected total degree per node, randomly labelled."""
    A = np.triu(rng.random((d, d)) < degree / (d - 1), 1)
    p = rng.permutation(d)
    return A[np.ix_(p, p)]


def order(D):
    """Topological order, or None when there is a cycle."""
    D, left, out = D.copy(), list(range(len(D))), []
    while left:
        s = next((i for i in left if not D[left, i].any()), None)
        if s is None:
            return None
        out.append(s)
        left.remove(s)
    return out


def meek(G):
    """Meek's rules R1-R3: orient every edge whose other direction would create a cycle or a new v-structure."""
    G = G.copy()
    d = len(G)
    changed = True
    while changed:
        changed = False
        for a in range(d):
            for b in range(d):
                if not (G[a, b] and G[b, a]):
                    continue
                into_a = G[:, a] & ~G[a, :]
                adj_b = G[:, b] | G[b, :]
                r1 = (into_a & ~adj_b).any()                                           # c -> a - b, c and b not adjacent
                r2 = (G[a] & ~G[:, a] & G[:, b] & ~G[b]).any()                         # a -> c -> b
                c = np.nonzero(G[a] & G[:, a] & G[:, b] & ~G[b])[0]                    # a - c -> b, twice, c's not adjacent
                r3 = any(not (G[x, y] or G[y, x]) for x, y in combinations(c, 2))
                if r1 or r2 or r3:
                    G[b, a] = False
                    changed = True
    return G


def cpdag(D):
    """The equivalence class of a DAG."""
    S = D | D.T
    G = S.copy()
    for k in range(len(D)):
        for i, j in combinations(np.nonzero(D[:, k])[0], 2):
            if not S[i, j]:
                G[k, i] = G[k, j] = False
    return meek(G)


def d_separated(D, i, j, S):
    """Reachability ("Bayes ball"): can a path from i reach j when S is observed?"""
    S = set(S)
    anc, stack = set(), list(S)
    while stack:
        n = stack.pop()
        if n not in anc:
            anc.add(n)
            stack += np.nonzero(D[:, n])[0].tolist()
    seen, stack = set(), [(i, "up")]
    while stack:
        n, way = stack.pop()
        if (n, way) in seen:
            continue
        seen.add((n, way))
        if n == j and n not in S:
            return False
        pa, ch = np.nonzero(D[:, n])[0].tolist(), np.nonzero(D[n])[0].tolist()
        if way == "up" and n not in S:
            stack += [(p, "up") for p in pa] + [(c, "down") for c in ch]
        elif way == "down":
            if n not in S:
                stack += [(c, "down") for c in ch]
            if n in anc:                                                               # an opened collider
                stack += [(p, "up") for p in pa]
    return True


def shd(A, B):
    """Structural Hamming distance: node pairs whose edge differs in presence, direction or orientedness."""
    i, j = np.triu_indices(len(A), 1)
    return int(((A[i, j] != B[i, j]) | (A[j, i] != B[j, i])).sum())


def skeleton_f1(A, B):
    """F1 of the adjacencies of estimate A against truth B."""
    i, j = np.triu_indices(len(A), 1)
    a, b = (A | A.T)[i, j], (B | B.T)[i, j]
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def direction_score(A, D):
    """Of the true edges whose adjacency was found, the share pointing the right way (undirected counts one half)."""
    i, j = np.nonzero(D & (A | A.T))
    return float(np.where(A[i, j] & A[j, i], 0.5, A[i, j]).mean()) if len(i) else float("nan")
