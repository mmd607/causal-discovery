"""Linear structural equation models x_j = sum_i W_ij x_i + e_j on a known DAG."""
from __future__ import annotations

import numpy as np

from .graphs import random_dag


def noise(kind, shape, rng):
    """Unit variance in every case."""
    if kind == "gaussian":
        return rng.normal(size=shape)
    if kind == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), shape)
    if kind == "exponential":
        return rng.exponential(size=shape) - 1
    raise ValueError(kind)


class SEM:
    """`hidden` extra root variables each cause two observed ones and are then dropped: unmeasured confounding."""

    def __init__(self, d=10, degree=3.0, kind="gaussian", hidden=0, rng=None):
        self.d, self.kind, self.hidden = d, kind, hidden
        self.D = random_dag(d, degree, rng)
        w = lambda s: rng.uniform(0.5, 2.0, s) * rng.choice([-1, 1], s)  # noqa: E731
        self.W = self.D * w((d, d))
        self.C = np.zeros((hidden, d))
        for h in range(hidden):
            self.C[h, rng.choice(d, 2, replace=False)] = w(2)

    def sample(self, n, rng, standardise=False):
        E = noise(self.kind, (n, self.d), rng) + noise(self.kind, (n, self.hidden), rng) @ self.C
        X = np.linalg.solve((np.eye(self.d) - self.W).T, E.T).T
        X = X - X.mean(0)
        return X / X.std(0) if standardise else X

    def total_effects(self):
        """T[i, j]: change in x_j when x_i is set one unit higher."""
        return np.linalg.inv(np.eye(self.d) - self.W) - np.eye(self.d)


def varsortability(X, D):
    """Share of causally ordered pairs in which the variance increases from cause to effect (Reisach et al. 2021).
    One half means the scale of the data says nothing; near one means sorting by variance reveals the order."""
    P, v = D.astype(float), X.var(0)
    good = total = 0.0
    for _ in range(len(D) - 1):
        i, j = np.nonzero(P)
        good += (v[i] < v[j]).sum()
        total += len(i)
        P = ((P @ D) > 0).astype(float)
    return float(good / total) if total else float("nan")


def effect_error(G, X, T):
    """Mean absolute error of the total effects obtained by regressing on (cause, parents of the cause) in DAG G."""
    d, S = len(G), X.T @ X / len(X)
    est = np.zeros((d, d))
    for i in range(d):
        z = [i, *np.nonzero(G[:, i])[0]]
        B = np.linalg.solve(S[np.ix_(z, z)] + 1e-10 * np.eye(len(z)), S[z])[0]
        est[i] = B
        est[i, z] = 0                                       # a parent is taken not to be affected by its child
    return float(np.abs(est - T)[~np.eye(d, dtype=bool)].mean())
