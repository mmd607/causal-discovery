import numpy as np
import pytest

from causallab import continuous, graphs, pc, score
from causallab.data import SEM, effect_error, varsortability


def rng(s=0):
    return np.random.default_rng(s)


def dag(d, *edges):
    D = np.zeros((d, d), bool)
    for i, j in edges:
        D[i, j] = True
    return D


def test_random_dags_are_acyclic():
    for s in range(20):
        assert graphs.order(graphs.random_dag(8, 3, rng(s))) is not None
    assert graphs.order(dag(3, (0, 1), (1, 2), (2, 0))) is None


def test_d_separation_on_textbook_graphs():
    chain, fork, coll = dag(3, (0, 1), (1, 2)), dag(3, (1, 0), (1, 2)), dag(4, (0, 1), (2, 1), (1, 3))
    for D in (chain, fork):
        assert not graphs.d_separated(D, 0, 2, []) and graphs.d_separated(D, 0, 2, [1])
    assert graphs.d_separated(coll, 0, 2, []) and not graphs.d_separated(coll, 0, 2, [1])
    assert not graphs.d_separated(coll, 0, 2, [3])                       # a collider's descendant opens it too


def test_d_separation_equals_zero_partial_correlation():
    r = rng(1)
    for s in range(10):
        m = SEM(6, 2.5, rng=rng(s))
        B = np.linalg.inv(np.eye(6) - m.W)
        C = B.T @ B
        for _ in range(30):
            i, j, *rest = r.permutation(6)
            S = rest[: r.integers(0, 4)]
            P = np.linalg.inv(C[np.ix_([i, j, *S], [i, j, *S])])
            assert graphs.d_separated(m.D, i, j, S) == (abs(P[0, 1]) / np.sqrt(P[0, 0] * P[1, 1]) < 1e-9)


def test_cpdag_matches_enumeration_of_the_equivalence_class():
    """An edge is directed in the CPDAG exactly when every equivalent DAG agrees on it."""
    def key(D):
        S = D | D.T
        v = frozenset((min(i, j), k, max(i, j)) for k in range(4) for i in np.nonzero(D[:, k])[0]
                      for j in np.nonzero(D[:, k])[0] if i < j and not S[i, j])
        return S.tobytes(), v
    classes = {}
    for D in score.all_dags(4):
        classes.setdefault(key(D), []).append(D)
    assert sum(map(len, classes.values())) == 543 and len(classes) == 185            # known counts for 4 nodes
    for members in classes.values():
        union = np.any(members, 0)
        assert all((graphs.cpdag(D) == union).all() for D in members)


def test_pc_with_perfect_tests_recovers_the_cpdag():
    for s in range(40):
        D = graphs.random_dag(8, 3, rng(s))
        assert (pc.pc(8, pc.oracle(D)) == graphs.cpdag(D)).all()


def test_bic_is_equal_within_a_class():
    X = rng(0).normal(size=(200, 3)) @ rng(1).normal(size=(3, 3))
    b = score.BIC(X)
    assert np.isclose(b.graph(dag(3, (0, 1), (1, 2))), b.graph(dag(3, (1, 0), (1, 2))))
    assert not np.isclose(b.graph(dag(3, (0, 1), (1, 2))), b.graph(dag(3, (0, 1), (2, 1))))


def test_exact_search_equals_brute_force():
    for s in range(5):
        X = SEM(4, 2, rng=rng(s)).sample(60, rng(s + 50))
        b = score.BIC(X)
        top = max(b.graph(D) for D in score.all_dags(4))
        E = score.exact(X)
        assert graphs.order(E) is not None and np.isclose(b.graph(E), top)
        assert b.graph(score.hill_climb(X)) <= top + 1e-9


def test_hill_climbing_stops_at_a_true_local_optimum():
    X = SEM(8, 3, rng=rng(1)).sample(3000, rng(2))
    b, D = score.BIC(X), score.hill_climb(X)
    for i in range(8):
        for j in range(8):
            E = D.copy()
            E[i, j], E[j, i] = (False, True) if D[i, j] else (i != j, False)
            assert graphs.order(E) is None or b.graph(E) <= b.graph(D) + 1e-6


def test_restarts_never_hurt_and_reach_the_optimum_more_often():
    gap = []
    for q in range(10):
        X = SEM(8, 3, rng=rng(q)).sample(3000, rng(q + 100))
        b = score.BIC(X)
        one, many, top = (b.graph(f(X)) for f in (score.hill_climb, score.hill_climb_restarts, score.exact))
        assert one <= many <= top + 1e-6
        gap.append((top - one, top - many))
    stuck = (np.array(gap) > 1e-6).sum(0)
    assert stuck[1] < stuck[0]


def test_restart_stream_never_contains_the_true_graph():
    """Seeding the restarts like the data would hand the search the answer."""
    r = rng([977, 0])
    tries = {graphs.random_dag(10, 3, r).tobytes() for _ in range(50)}
    assert not any(SEM(10, 3, rng=rng(s)).D.tobytes() in tries for s in range(100))


def test_acyclicity_function():
    r = rng(0)
    W = SEM(6, 3, rng=r).W
    assert abs(continuous.acyclicity(W)[0]) < 1e-9
    W = r.normal(size=(5, 5)) * 0.5
    h, g = continuous.acyclicity(W)
    E = np.zeros((5, 5))
    E[1, 3] = 1e-6
    assert h > 0 and np.isclose((continuous.acyclicity(W + E)[0] - continuous.acyclicity(W - E)[0]) / 2e-6, g[1, 3], rtol=1e-4)


def test_notears_returns_a_dag_and_finds_easy_graphs():
    m = SEM(6, 2, rng=rng(3))
    D, _ = continuous.notears(m.sample(2000, rng(4)))
    assert graphs.order(D) is not None and graphs.shd(D, m.D) <= 2


@pytest.mark.parametrize("kind", ["uniform", "exponential"])
def test_lingam_orients_what_gaussian_methods_cannot(kind):
    score_ = []
    for s in range(6):
        m = SEM(5, 2, kind, rng=rng(s))
        score_.append(graphs.direction_score(continuous.lingam(m.sample(3000, rng(s + 100), standardise=True)), m.D))
    assert np.nanmean(score_) > 0.9


def test_varsortability_and_effects():
    m = SEM(8, 3, rng=rng(0))
    X = m.sample(5000, rng(1))
    assert varsortability(X, m.D) > 0.8
    assert effect_error(m.D, X, m.total_effects()) < 0.06 < effect_error(np.zeros_like(m.D), X, m.total_effects())
