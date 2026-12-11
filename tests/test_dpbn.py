"""Unit tests for the dpbn package.  Run:  python3 -m pytest -q tests   (from experiments/)."""
import itertools
import math
import os
import sys

import numpy as np
import pytest
from scipy.stats import chi2, chi2_contingency, chisquare

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dpbn.bn import contingency, load
from dpbn.citests import FAIL, REJECT, g2_stratified, mc_test, naive_test, release
from dpbn.mechanisms import Mechanism, analytic_gaussian_sigma
from dpbn.pc import pc_skeleton, skeleton_metrics
from dpbn.postprocess import project_mixed, project_simplex
from dpbn.stats import predicted_noise_term, wilson

RNG = np.random.default_rng(123)


# ------------------------------------------------------------------ networks
def test_networks_load():
    ins, sur = load("insurance"), load("survey")
    assert len(ins.nodes) == 27 and len(ins.arcs()) == 52
    assert len(sur.nodes) == 6 and len(sur.arcs()) == 6


def test_survey_dseparation_matches_manuscript():
    s = load("survey")
    # implied (Section 3 of the revision)
    assert s.dsep("O", "R", ["E"]) and s.dsep("A", "S") and s.dsep("A", "T", ["E"]) and s.dsep("E", "T", ["O", "R"])
    # the three nulls of the submitted paper are NOT implied
    assert not s.dsep("O", "R", ["T"]) and not s.dsep("A", "S", ["E"]) and not s.dsep("E", "T", ["R"])


def test_marginal_matches_brute_force_joint():
    s = load("survey")
    # brute-force joint by multiplying all CPTs
    J = np.ones([s.card(v) for v in s.nodes])
    for v in s.nodes:
        J = J * _expand(s, v)
    assert math.isclose(J.sum(), 1.0)
    for q in (["T", "A"], ["E", "O", "R"], ["S"]):
        keep = [s.nodes.index(v) for v in q]
        M = J.sum(tuple(i for i in range(len(s.nodes)) if i not in keep))  # axes in sorted(keep) order
        M = M.transpose([sorted(keep).index(k) for k in keep])            # -> query order
        assert np.allclose(M, s.marginal(q), atol=1e-12)


def _expand(net, v):
    """CPT of v broadcast to the full joint axis order net.nodes."""
    vs = net.parents[v] + [v]
    A = net.cpt[v]
    order = sorted(range(len(vs)), key=lambda i: net.nodes.index(vs[i]))
    A = np.transpose(A, order)
    shp = [1] * len(net.nodes)
    for i in order:
        shp[net.nodes.index(vs[i])] = net.card(vs[i])
    return A.reshape(shp)


def test_sampler_matches_exact_marginal():
    net = load("insurance")
    D = net.sample(200_000, RNG)
    for q in (["Accident"], ["Age", "SocioEcon"], ["MedCost"]):
        P = net.marginal(q).ravel()
        obs = contingency(D, [net.index(v) for v in q], net.cards(q)).ravel()
        keep = P * len(D) > 5
        _, p = chisquare(obs[keep], P[keep] / P[keep].sum() * obs[keep].sum())
        assert p > 1e-4, q


# ------------------------------------------------------------ post-processing
def test_projection_feasible_and_scale_equivariant():
    V = RNG.normal(10, 30, (200, 12))
    for N in (50.0, 1000.0):
        X = project_simplex(V, N)
        assert np.allclose(X.sum(1), N) and (X >= 0).all()
    # Proposition 1: Pi_{S_N}(v) = N * Pi_Delta(v / N)
    assert np.allclose(project_simplex(V, 300.0), 300.0 * project_simplex(V / 300.0, 1.0))


def test_mixed_projection_reduces_to_euclidean_and_is_optimal():
    V = RNG.normal(5, 20, (100, 9))
    assert np.allclose(project_mixed(V, 60.0, 1.0 - 1e-9), project_simplex(V, 60.0), atol=1e-6)
    g = 0.9
    X = project_mixed(V, 60.0, g)
    assert np.allclose(X.sum(1), 60.0) and (X >= -1e-12).all()
    f = lambda v, x: (1 - g) * np.abs(v - x).sum() + g * ((v - x) ** 2).sum()
    for v, x in zip(V[:10], X[:10]):
        for _ in range(300):   # no feasible random perturbation improves the objective
            d = RNG.normal(0, 0.2, v.size); d -= d.mean(); y = x + d
            if (y >= 0).all():
                assert f(v, y) >= f(v, x) - 1e-8


# ------------------------------------------------------------------- tests
def test_g2_matches_scipy():
    T = np.array([[30., 10, 5], [20, 25, 15]])
    G, df, ab = g2_stratified(T[None, None], 0.0)
    ref = chi2_contingency(T, correction=False, lambda_="log-likelihood")
    assert math.isclose(G[0], ref.statistic, rel_tol=1e-10) and df[0] == ref.dof and not ab[0]


def test_stratified_g2_sums_strata():
    A = np.array([[30., 10], [20, 25]]); B = np.array([[12., 14], [9, 30]])
    G, df, _ = g2_stratified(np.stack([A, B])[None], 0.0)
    GA, _, _ = g2_stratified(A[None, None], 0.0); GB, _, _ = g2_stratified(B[None, None], 0.0)
    assert math.isclose(G[0], GA[0] + GB[0]) and df[0] == 2


def test_rule_of_five_abstains():
    T = np.array([[[1., 0], [0, 2]]])[None]
    d, _, _ = naive_test(T, 0.05, 5.0)
    assert d[0] == -1


def test_mc_test_has_nominal_level_and_naive_does_not():
    P = np.outer([.5, .5], [.4, .6]).ravel()
    T = RNG.multinomial(500, P, size=600).reshape(600, 1, 2, 2).astype(float)
    mech = Mechanism(0.05)
    Tt, Nu = release(T, mech, 1.0, RNG)
    dn, _, _ = naive_test(Tt)
    dm, _, _ = mc_test(Tt, Nu, mech, 1.0, RNG, m=100)
    lo, hi = wilson((dm == REJECT).sum(), dm.size, 0.999)
    assert lo <= 0.05 <= hi + 0.02
    assert (dn == REJECT).mean() > 0.3


# -------------------------------------------------------------- mechanisms
def test_mechanism_scales_and_variances():
    for adj, l1 in (("substitution", 2.0), ("addremove", 1.0), ("legacy", 1.0)):
        m = Mechanism(0.5, "laplace", adj)
        assert m.scale == l1 / 0.5
        x = m.noise(200_000, RNG)
        assert abs(x.var() / m.variance - 1) < 0.03
    g = Mechanism(0.5, "geometric")
    x = g.noise(200_000, RNG)
    assert abs(x.var() / g.variance - 1) < 0.03 and np.allclose(x, np.round(x))


def test_analytic_gaussian_sigma_is_tight():
    from scipy.stats import norm
    eps, delta, l2 = 1.0, 1e-6, math.sqrt(2)
    s = analytic_gaussian_sigma(eps, delta, l2)
    d = lambda s: norm.cdf(l2 / (2 * s) - eps * s / l2) - math.exp(eps) * norm.cdf(-l2 / (2 * s) - eps * s / l2)
    assert d(s) <= delta * 1.0001 and d(0.99 * s) > delta


def test_predicted_noise_term_uniform_closed_form():
    r, c, N, eps = 3, 4, 1000.0, 0.3
    P = np.full((1, r, c), 1 / (r * c))
    var = 2 / eps ** 2
    assert math.isclose(predicted_noise_term(P, N, var), 2 * r * (r - 1) * c * (c - 1) / (eps ** 2 * N))


# ----------------------------------------------------------------------- PC
def test_pc_with_dsep_oracle_recovers_true_skeleton():
    for name in ("survey", "insurance"):
        net = load(name)
        oracle = lambda x, y, S: FAIL if net.dsep(x, y, S) else REJECT
        est, _ = pc_skeleton(net.nodes, oracle, max_order=len(net.nodes) - 2)
        m = skeleton_metrics(est, net.skeleton(), len(net.nodes))
        assert m["shd"] == 0, (name, m)
