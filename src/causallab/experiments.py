"""The benchmark behind the README. CPU only; every number is a mean over independently drawn graphs.

    samples   10 nodes, more and more data: distance to the true equivalence class, and how close greedy search gets
              to the exact optimum
    scale     the same data raw and standardised: which methods were reading the variances?
    noise     Gaussian and non-Gaussian noise: when can directions be identified at all?
    hidden    unmeasured common causes
    size      5 to 40 nodes: accuracy and run time
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import continuous, graphs, pc, score
from .data import SEM, effect_error, varsortability

STAGES = ["samples", "scale", "noise", "hidden", "size"]


def _pc(X):
    return pc.pc(X.shape[1], pc.fisher_z(X))


def _random_order(X):
    """Chance level that still knows how to select parents: a random order instead of a causal one."""
    return score.from_order(X, np.random.default_rng(len(X)).permutation(X.shape[1]))


METHODS = {"PC": _pc, "hill climbing": score.hill_climb, "climbing, 50 restarts": score.hill_climb_restarts,
           "exact BIC": score.exact, "NOTEARS": lambda X: continuous.notears(X)[0],
           "NOTEARS, standardised": lambda X: continuous.notears(X / X.std(0))[0],
           "LiNGAM": continuous.lingam, "sort by variance": continuous.sort_by_variance, "random order": _random_order}


def _job(j):
    """One data set, several methods. DAG outputs are compared as equivalence classes for `shd`, as DAGs for `direction`."""
    m = SEM(j["d"], j.get("degree", 3.0), j.get("kind", "gaussian"), j.get("hidden", 0), np.random.default_rng(j["seed"]))
    X = m.sample(j["n"], np.random.default_rng(j["seed"] + 10**6), j.get("std", False))
    truth, out = graphs.cpdag(m.D), []
    b = score.BIC(X)
    scale = 1.0 if j.get("std") else None
    for name in j["methods"]:
        t = time.time()
        G = METHODS[name](X)
        sec = time.time() - t
        C = G if name == "PC" else graphs.cpdag(G)
        r = dict(method=name, shd=graphs.shd(C, truth), f1=graphs.skeleton_f1(C, m.D), direction=graphs.direction_score(G, m.D),
                 edges=int(np.triu(C | C.T, 1).sum()), true_edges=int(m.D.sum()), seconds=sec)
        if name != "PC":
            r["bic"] = b.graph(G)
            if scale is None:
                r["effect"] = effect_error(G, X, m.total_effects())
        out.append({**{k: v for k, v in j.items() if k != "methods"}, **r})
    if scale is None:
        ref = dict(varsort=varsortability(X, m.D), bic_true=b.graph(m.D), effect_true=effect_error(m.D, X, m.total_effects()),
                   effect_none=effect_error(np.zeros_like(m.D), X, m.total_effects()))
        out = [{**r, **ref} for r in out]
    return out


def _table(rows, by, keys, log):
    for v in dict.fromkeys(r[by] for r in rows):
        for m in dict.fromkeys(r["method"] for r in rows):
            R = [r for r in rows if r[by] == v and r["method"] == m]
            if R:
                log(f"  {by} {str(v):12s} {m:22s} " + "  ".join(f"{k} {np.nanmean([r[k] for r in R]):.3f}" for k in keys if k in R[0]))


def _go(pool, jobs):
    return [r for out in pool.map(_job, jobs, chunksize=2) for r in out]


def stage_samples(pool, S, quick, log):
    ms = ["PC", "hill climbing", "climbing, 50 restarts", "exact BIC", "NOTEARS", "NOTEARS, standardised"]
    ns = [100, 1000] if quick else [50, 100, 300, 1000, 3000, 10_000, 30_000]
    rows = _go(pool, [dict(d=6 if quick else 10, n=n, seed=s, methods=ms) for n in ns for s in range(S)])
    _table(rows, "n", ["shd", "f1", "effect", "effect_true", "effect_none"], log)
    hit = {}
    for n in ns:
        g = {(r["seed"], r["method"]): r["bic"] for r in rows if r["n"] == n and r["method"] != "PC"}
        T = {r["seed"]: r["bic_true"] for r in rows if r["n"] == n}
        hit[str(n)] = dict(restarts=float(np.mean([g[s, "climbing, 50 restarts"] > g[s, "exact BIC"] - 1e-6 for s in range(S)])), greedy=float(np.mean([g[s, "hill climbing"] > g[s, "exact BIC"] - 1e-6 for s in range(S)])),
                           truth=float(np.mean([T[s] > g[s, "exact BIC"] - 1e-6 for s in range(S)])))
    log("  share reaching the optimum, and share where the true graph is the optimum: " + str(hit))
    return dict(rows=rows, optimum=hit)


def stage_scale(pool, S, quick, log):
    ms = ["PC", "hill climbing", "climbing, 50 restarts", "NOTEARS", "sort by variance", "random order"]
    rows = _go(pool, [dict(d=8 if quick else 20, n=1000, seed=s, std=std, methods=ms) for std in (False, True) for s in range(S)])
    _table(rows, "std", ["shd", "f1", "direction", "varsort"], log)
    return dict(rows=rows)


def stage_noise(pool, S, quick, log):
    ms = ["PC", "hill climbing", "climbing, 50 restarts", "LiNGAM", "random order"]
    rows = _go(pool, [dict(d=6 if quick else 10, n=n, kind=k, seed=s, std=True, methods=ms) for k in ("gaussian", "uniform", "exponential")
                      for n in ([1000] if quick else [100, 300, 1000, 3000]) for s in range(S)])
    for n in dict.fromkeys(r["n"] for r in rows):
        log(f"  n = {n}")
        _table([r for r in rows if r["n"] == n], "kind", ["direction", "shd", "f1"], log)
    return dict(rows=rows)


def stage_hidden(pool, S, quick, log):
    ms = ["PC", "hill climbing", "climbing, 50 restarts", "exact BIC"]
    rows = _go(pool, [dict(d=6 if quick else 10, n=3000, degree=2.0, hidden=h, seed=s, methods=ms) for h in ([0, 2] if quick else [0, 1, 2, 4, 6])
                      for s in range(S)])
    _table(rows, "hidden", ["shd", "f1", "edges", "true_edges", "effect", "effect_none"], log)
    return dict(rows=rows)


def stage_size(pool, S, quick, log):
    ms = ["PC", "hill climbing", "climbing, 50 restarts", "NOTEARS", "LiNGAM"]
    k = max(2, S // 5)
    ds = [5, 8] if quick else [5, 10, 20, 30, 40]
    rows = _go(pool, [dict(d=d, n=1000, seed=s, methods=ms + (["exact BIC"] if d <= 10 else [])) for d in reversed(ds) for s in range(k)])
    for d, r in ([] if quick else [(12, 2), (14, 2), (15, 2)]):
        rows += _go(pool, [dict(d=d, n=1000, seed=s, methods=["exact BIC"]) for s in range(r)])
    _table(sorted(rows, key=lambda r: r["d"]), "d", ["f1", "shd", "seconds"], log)
    return dict(rows=rows)


def run(only=None, quick=False, log=print):
    S = 4 if quick else 100
    res = dict(seconds={}, config=dict(quick=quick, graphs=S))
    with ProcessPoolExecutor(6) as pool:
        for s in only or STAGES:
            t = time.time()
            log(f"== {s}")
            res[s] = globals()[f"stage_{s}"](pool, S, quick, log)
            res["seconds"][s] = time.time() - t
            log(f"   {res['seconds'][s]:.0f}s")
    return res
