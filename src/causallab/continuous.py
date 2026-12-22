"""NOTEARS (Zheng et al. 2018) and DirectLiNGAM (Shimizu et al. 2011), plus the order-by-variance baseline."""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from .graphs import order
from .score import from_order


def acyclicity(W):
    """h(W) = tr exp(W o W) - d, zero exactly on DAGs, and its gradient."""
    with np.errstate(all="ignore"):
        E = expm(W * W)
        h, g = np.trace(E) - len(W), 2 * E.T * W
    if np.isfinite(h) and np.isfinite(g).all():
        return h, g
    return 1e100, np.zeros_like(W)                                        # overflow on a wild trial step: reject it


def notears(X, lam=0.1, threshold=0.3, max_iter=100, h_tol=1e-8, rho_max=1e16):
    """Least squares + L1 under h(W) = 0, by augmented Lagrangian. Returns (DAG, weights)."""
    n, d = X.shape
    S = X.T @ X / n
    I = np.eye(d)

    def f(v, rho, a):
        W = (v[:d * d] - v[d * d:]).reshape(d, d)
        R = I - W
        h, gh = acyclicity(W)
        g = -S @ R + (rho * h + a) * gh
        val = 0.5 * np.trace(R.T @ S @ R) + 0.5 * rho * h * h + a * h + lam * v.sum()
        return val, np.concatenate([g.ravel() + lam, -g.ravel() + lam])

    v, rho, a, h = np.zeros(2 * d * d), 1.0, 0.0, np.inf
    b = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]
    for _ in range(max_iter):
        while True:
            new = minimize(f, v, args=(rho, a), jac=True, method="L-BFGS-B", bounds=b).x
            h_new = acyclicity((new[:d * d] - new[d * d:]).reshape(d, d))[0]
            if h_new > 0.25 * h and rho < rho_max:
                rho *= 10
            else:
                break
        v, h = new, h_new
        a += rho * h
        if h < h_tol or rho >= rho_max:
            break
    W = (v[:d * d] - v[d * d:]).reshape(d, d)
    t = threshold
    while order(np.abs(W) > t) is None:                                   # rarely needed: remove the last weak cycles
        t = np.abs(W)[np.abs(W) > t].min()
    return np.abs(W) > t, W


def _entropy(u):
    """Hyvarinen's maximum-entropy approximation for standardised u."""
    return ((1 + np.log(2 * np.pi)) / 2 - 79.047 * (np.mean(np.log(np.cosh(u)), 0) - 0.37457) ** 2
            - 7.4129 * np.mean(u * np.exp(-u * u / 2), 0) ** 2)


def direct_lingam(X):
    """Repeatedly extract the most exogenous variable: the one whose regressions leave residuals independent of it.
    Needs non-Gaussian noise; with Gaussian noise the direction is not identifiable at all."""
    X, left, seq = X - X.mean(0), list(range(X.shape[1])), []
    X = X.copy()
    while len(left) > 1:
        Z = X[:, left] / X[:, left].std(0)
        H = _entropy(Z)
        C = Z.T @ Z / len(Z)
        k = np.zeros(len(left))
        for a in range(len(left)):
            o = [b for b in range(len(left)) if b != a]
            q = np.sqrt(np.maximum(1 - C[a, o] ** 2, 1e-12))
            rb = (Z[:, o] - Z[:, [a]] * C[a, o]) / q                      # b regressed on a
            ra = (Z[:, [a]] - Z[:, o] * C[a, o]) / q                      # a regressed on b
            diff = (H[o] + _entropy(ra)) - (H[a] + _entropy(rb))          # > 0 favours a -> b
            k[a] = -(np.minimum(0, diff) ** 2).sum()
        r = left[int(k.argmax())]
        seq.append(r)
        left.remove(r)
        X[:, left] -= X[:, [r]] @ (X[:, [r]].T @ X[:, left]) / (X[:, r] @ X[:, r])
    return seq + left


def lingam(X):
    return from_order(X, direct_lingam(X))


def sort_by_variance(X):
    """No causal reasoning whatsoever: order the variables by variance, then regress on predecessors."""
    return from_order(X, np.argsort(X.var(0)))
