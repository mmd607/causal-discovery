<p align="center"><img src="docs/banner.svg" width="100%" alt="Causal discovery"></p>

# Causal discovery: recovering cause-and-effect graphs, scored against known ones

[![tests](https://github.com/mmd607/causal-discovery/actions/workflows/tests.yml/badge.svg)](https://github.com/mmd607/causal-discovery/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy / SciPy](https://img.shields.io/badge/NumPy%20%2F%20SciPy-013243?logo=numpy&logoColor=white)
![Licence](https://img.shields.io/badge/licence-MIT-2f7a54)

[What is implemented](#what-is-implemented) · [Results](#results-docsresultsjson) · [Honest caveats](#honest-caveats) · [Run it](#run-it)

PC, greedy search, exact search, NOTEARS and DirectLiNGAM from scratch in NumPy/SciPy, run on data from
graphs that are known. The questions: what can the data identify, does the search or the score fail, and
**how much of a method's success comes from an accident of the benchmark?**

![benchmark](docs/benchmark.png)

## What is implemented

| module | contents |
|---|---|
| `graphs.py` | d-separation, equivalence classes (CPDAGs), Meek's rules, structural Hamming distance (SHD) |
| `pc.py` | PC-stable with partial-correlation tests, or with a perfect oracle |
| `score.py` | Gaussian BIC; hill climbing, with or without random restarts; the **exact** best graph by dynamic programming, to about 15 variables |
| `continuous.py` | NOTEARS (augmented Lagrangian), DirectLiNGAM, and "sort the variables by variance" as a control |
| `data.py` | random linear models, three noise types, hidden confounders, true causal effects |

## Results (`docs/results.json`)

Averages over 100 random graphs (20 per size in (f), 2 above 10 variables), with 3 edges per node on average (2 in (e)).
SHD counts wrong, missing or misoriented edges against the true equivalence class; lower is better.

### (c) The benchmark gives the answer away

In the usual simulated data, variance grows along the causal order: 97% of ordered pairs here. Standardising
the columns removes that clue and changes nothing causal. On 20 variables with 1,000 samples:

| method | SHD, raw data | SHD, standardised |
|---|---|---|
| NOTEARS | **1.9** | 28.7 |
| sort by variance (no causal reasoning) | 8.8 | 63.4 |
| random order | 61.5 | 61.5 |
| hill climbing, 50 restarts | 15.8 | 15.1 |
| PC | 18.4 | 18.4 |

NOTEARS goes from best to nearly the worst of the real methods, and its edge directions drop from 99% right to
53%, a coin flip. Sorting by variance beats PC on raw data. This reproduces Reisach et al. (2021). In fairness,
equal noise variances really do identify the graph; the point is that real data rarely comes in such units.

### (a, b) Is it the search or the score?

On 10 variables the exact optimum can be computed, which separates two kinds of failure:

| samples | exact search, SHD | true graph has the best score | greedy finds the best score | with 50 restarts |
|---|---|---|---|---|
| 100 | 5.6 | 18% | 2% | 30% |
| 1,000 | 1.7 | 54% | 3% | 41% |
| 30,000 | **0.2** | 91% | 6% | 46% |

The score works: with enough data its optimum is the truth. Plain hill climbing is what fails. Its SHD stays near
14.6 from 50 samples to 30,000, because it stops at a local optimum. Restarts cut that to 3.7 without solving it.

### (d) When can directions be known?

With Gaussian noise, some directions cannot be learned from any amount of data. LiNGAM gets 54% right there, close
to chance. With non-Gaussian noise it gets **95–99% right from 100 samples** and 99.8% or more from 3,000.
Methods that use only covariances stay near 82% whatever the noise.

### (e) Hidden common causes

Every method here assumes there are none. Six of them among 10 observed variables raise exact search from 0.6 errors to
9.8 and add about 7 false edges per graph. PC degrades most slowly, from 2.7 to 8.6.

### (f) Cost

Exact search takes 0.015 s at 10 variables and 0.5 s at 15, and roughly doubles or more with each one added. At 40
variables PC needs 0.3 s, NOTEARS 16 s, and 50 restarts 58 s.

## Honest caveats

* Everything is linear and simulated, with edge weights of 0.5–2. Real systems are neither.
* NOTEARS uses the common defaults (λ = 0.1, threshold 0.3) on both scales. Retuning them for standardised data
  might recover part of the loss.
* PC uses α = 0.01 at every sample size, and its many tests on dense graphs are its weak point.
* DAG methods are compared as equivalence classes, so they are not penalised for directions nobody could know.
  LiNGAM's extra knowledge is therefore visible only in the direction score.
* The restarts draw random graphs of about the right density, a mild advantage. An early version also shared a random
  seed with the data, so the first restart *was* the true graph. A test now guards against that.
* PC and score search on Gaussian data return a class of graphs. Effects computed from one member can be wrong.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                                     # 15 tests, ~10 s
python -m causallab benchmark                 # ~16 min on 6 CPU processes
python -m causallab benchmark --quick         # smoke test
python -m causallab benchmark --only scale    # one stage
```

```python
import numpy as np
from causallab import graphs, score
from causallab.data import SEM

model = SEM(d=8, degree=2, rng=np.random.default_rng(0))
X = model.sample(5000, np.random.default_rng(1))
found = graphs.cpdag(score.exact(X))
print("wrong edges:", graphs.shd(found, graphs.cpdag(model.D)))
```

The tests check:
* d-separation against exact partial correlations;
* equivalence classes against all 543 four-node DAGs (185 classes);
* PC with perfect tests recovers the true class;
* exact search equals brute force, and hill climbing really stops at a local optimum;
* the NOTEARS constraint and its gradient;
* LiNGAM orients edges under non-Gaussian noise.

## References

* P. Spirtes, C. Glymour, R. Scheines (2000), *Causation, Prediction, and Search*.
* D. Colombo, M. Maathuis (2014), *Order-independent constraint-based causal structure learning*.
* T. Silander, P. Myllymäki (2006), *A simple approach for finding the globally optimal Bayesian network structure*.
* X. Zheng et al. (2018), *DAGs with NO TEARS*.
* S. Shimizu et al. (2011), *DirectLiNGAM*.
* A. Reisach, C. Seiler, S. Weichwald (2021), *Beware of the simulated DAG!*

MIT license.
