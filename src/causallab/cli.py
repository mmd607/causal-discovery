"""`python -m causallab benchmark [--quick] [--only STAGE ...]` writes docs/results.json and docs/benchmark.png."""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import STAGES, run  # noqa: E402

COL = {"PC": "#2563eb", "hill climbing": "#86efac", "climbing, 50 restarts": "#16a34a", "exact BIC": "#111827", "NOTEARS": "#dc2626", "NOTEARS, standardised": "#fca5a5", "LiNGAM": "#9333ea",
       "sort by variance": "#ea580c", "random order": "#9ca3af"}


def _line(ax, rows, x, y, methods, **kw):
    for m in methods:
        R = [r for r in rows if r["method"] == m]
        xs = sorted({r[x] for r in R})
        v = [np.array([r[y] for r in R if r[x] == q], float) for q in xs]
        mu = np.array([np.nanmean(q) for q in v])
        se = np.array([1.96 * np.nanstd(q) / np.sqrt(len(q)) for q in v])
        ax.plot(xs, mu, "o-", ms=4, color=COL[m], label=m, **kw)
        ax.fill_between(xs, mu - se, mu + se, color=COL[m], alpha=0.15, lw=0)


def plot(res, path):
    fig, axs = plt.subplots(2, 3, figsize=(17.5, 10))
    if "samples" in res:
        S = res["samples"]
        ax = axs[0, 0]
        _line(ax, S["rows"], "n", "shd", ("PC", "hill climbing", "climbing, 50 restarts", "exact BIC", "NOTEARS", "NOTEARS, standardised"))
        ax.set(xscale="log", xlabel="samples", ylabel="structural Hamming distance to the true class", ylim=(0, 22),
               title="(a) Distance to the truth as data grows")
        ax.legend(fontsize=9, ncol=2, loc="upper center")
        ax = axs[0, 1]
        ns = [int(n) for n in S["optimum"]]
        ax.plot(ns, [v["greedy"] for v in S["optimum"].values()], "o-", color=COL["hill climbing"], label="greedy search reaches the best score")
        ax.plot(ns, [v["restarts"] for v in S["optimum"].values()], "o-", color=COL["climbing, 50 restarts"], label="with 50 random restarts")
        ax.plot(ns, [v["truth"] for v in S["optimum"].values()], "s-", color=COL["exact BIC"], label="the true graph has the best score")
        ax.set(xscale="log", xlabel="samples", ylabel="share of graphs", ylim=(-0.03, 1.03), title="(b) Is it the search or the score that fails?")
        ax.legend(fontsize=9)
    if "scale" in res:
        ax = axs[0, 2]
        rows = res["scale"]["rows"]
        ms = ["PC", "hill climbing", "climbing, 50 restarts", "NOTEARS", "sort by variance", "random order"]
        for j, (std, lab, col) in enumerate(((False, "raw data", "#fb923c"), (True, "standardised data", "#2563eb"))):
            v = [[r["shd"] for r in rows if r["method"] == m and r["std"] == std] for m in ms]
            ax.bar(np.arange(len(ms)) + (j - 0.5) * 0.38, [np.mean(q) for q in v], 0.38, color=col, label=lab,
                   yerr=[1.96 * np.std(q) / np.sqrt(len(q)) for q in v], capsize=3, error_kw=dict(lw=0.8))
        ax.set_xticks(range(len(ms)), [m.replace(" ", "\n", 1) for m in ms], fontsize=9)
        ax.set(ylabel="structural Hamming distance (lower is better)", title="(c) Rescale the columns and see who was reading variances")
        ax.legend(fontsize=9)
    if "noise" in res:
        ax = axs[1, 0]
        rows = res["noise"]["rows"]
        for kind, ls in (("gaussian", ":"), ("uniform", "--"), ("exponential", "-")):
            for m in ("climbing, 50 restarts", "LiNGAM"):
                R = [r for r in rows if r["method"] == m and r["kind"] == kind]
                ns = sorted({r["n"] for r in R})
                ax.plot(ns, [np.nanmean([r["direction"] for r in R if r["n"] == n]) for n in ns], "o" + ls, ms=4, color=COL[m], label=f"{m}, {kind} noise")
        ax.axhline(0.5, color="k", lw=0.7)
        ax.set(xscale="log", xlabel="samples", ylabel="true edges pointing the right way", ylim=(0.4, 1.02),
               title="(d) Non-Gaussian noise makes directions identifiable")
        ax.legend(fontsize=8)
    if "hidden" in res:
        ax = axs[1, 1]
        rows = res["hidden"]["rows"]
        _line(ax, rows, "hidden", "shd", ("PC", "hill climbing", "climbing, 50 restarts", "exact BIC"))
        ax.set(xlabel="unmeasured common causes (10 observed variables)", ylabel="structural Hamming distance", ylim=(0, None),
               title="(e) Hidden confounders hurt every method here")
        ax.legend(fontsize=9)
    if "size" in res:
        ax = axs[1, 2]
        _line(ax, res["size"]["rows"], "d", "seconds", ("PC", "hill climbing", "climbing, 50 restarts", "NOTEARS", "LiNGAM", "exact BIC"))
        ax.set(yscale="log", xlabel="variables", ylabel="seconds per graph", title="(f) The price of exact search is exponential")
        ax.legend(fontsize=9)
    fig.suptitle("Causal discovery against known graphs: what the data identify, and what the benchmark gives away", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="causallab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--only", nargs="*", choices=list(STAGES))
    b.add_argument("--out", default="docs")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "results.json")
    old = json.load(open(jp)) if (a.only and os.path.exists(jp)) else {}
    res = run(a.only, a.quick)
    secs = {**old.get("seconds", {}), **res.pop("seconds")}
    old.update(res)
    old["seconds"] = secs
    with open(jp, "w") as f:
        json.dump(old, f)
    plot(old, os.path.join(a.out, "benchmark.png"))
    print("wrote", jp)
    return 0
