"""PC-stable skeleton learning on (a) raw data or (b) privately released contingency tables.

Table-release model (the setting of the paper): before any learning, the publisher releases
every marginal table the learner may need -- all 2-way tables (order-0 tests) and, for
max_order >= 1, all (2+l)-way tables for l = 1..max_order.  A CI test X _||_ Y | S with
|S| = l is then computed from the released table on {X, Y} u S, so every CI test is
post-processing and the total budget is fixed in advance by basic composition:
    sum_k eps_k = eps_total.
Budget allocation across tables:
    'uniform'   : eps_k = eps_total / K
    'sqrtcells' : eps_k proportional to sqrt(cells_k), which equalises the inflation level
                  kappa of Corollary 1 (eps_k >= sqrt(2 cells_k / (kappa N))) across tables.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .bn import contingency
from .citests import ABSTAIN, REJECT, g2_stratified, mc_test, naive_test, release
from .mechanisms import Mechanism


def _ci_view(table: np.ndarray, vars_sorted: tuple, x, y, S) -> np.ndarray:
    """Rearrange a table over vars_sorted into shape (1, s, r, c) for testing x _||_ y | S."""
    order = [vars_sorted.index(v) for v in list(S) + [x, y]]
    T = np.transpose(table, order)
    r, c = T.shape[-2], T.shape[-1]
    return T.reshape(1, -1, r, c)


class DataTester:
    """Non-private G^2 test on the raw data (same rule of five as the private tests)."""

    def __init__(self, data, net, alpha=0.05, min_expected=5.0):
        self.data, self.net, self.alpha, self.me = data, net, alpha, min_expected
        self.col = {v: i for i, v in enumerate(net.nodes)}

    def __call__(self, x, y, S):
        vs = list(S) + [x, y]
        T = contingency(self.data, [self.col[v] for v in vs], self.net.cards(vs))
        r, c = T.shape[-2], T.shape[-1]
        d, _, _ = naive_test(T.reshape(1, -1, r, c), self.alpha, self.me)
        return int(d[0])


@dataclass
class ReleasedTables:
    net: object
    data: np.ndarray
    max_order: int
    eps_total: float
    rng: np.random.Generator
    alloc: str = "uniform"
    kind: str = "laplace"
    adjacency: str = "substitution"
    gamma: float = 1.0
    tables: dict = field(default_factory=dict)

    def __post_init__(self):
        nodes = sorted(self.net.nodes)
        col = {v: i for i, v in enumerate(self.net.nodes)}
        sets = [tuple(c) for k in range(2, self.max_order + 3) for c in itertools.combinations(nodes, k)]
        cells = np.array([np.prod(self.net.cards(s)) for s in sets], float)
        if self.alloc == "uniform":
            w = np.ones(len(sets))
        elif self.alloc == "sqrtcells":
            w = np.sqrt(cells)
        else:
            raise ValueError(self.alloc)
        eps_k = self.eps_total * w / w.sum()
        self.K = len(sets)
        self.eps_k = dict(zip(sets, eps_k))
        for s, e in zip(sets, eps_k):
            T = contingency(self.data, [col[v] for v in s], self.net.cards(s))
            mech = Mechanism(float(e), self.kind, self.adjacency)
            Tt, Nu = release(T[None], mech, self.gamma, self.rng)
            self.tables[s] = (Tt[0], float(Nu[0]), mech)

    def get(self, x, y, S):
        key = tuple(sorted({x, y, *S}))
        Tt, Nu, mech = self.tables[key]
        return _ci_view(Tt, key, x, y, S), Nu, mech


class ReleasedTester:
    def __init__(self, released: ReleasedTables, test="naive", alpha=0.05, m=100,
                 min_expected=5.0, rng=None):
        self.rel, self.test, self.alpha, self.m, self.me = released, test, alpha, m, min_expected
        self.rng = rng or np.random.default_rng(0)

    def __call__(self, x, y, S):
        T, Nu, mech = self.rel.get(x, y, S)
        if self.test == "naive":
            d, _, _ = naive_test(T, self.alpha, self.me)
        else:
            d, _, _ = mc_test(T, np.array([Nu]), mech, self.rel.gamma, self.rng,
                              self.alpha, self.m, self.me)
        return int(d[0])


def pc_skeleton(nodes, tester, max_order: int):
    """PC-stable skeleton. An edge is removed when some test fails to reject or abstains."""
    nodes = list(nodes)
    adj = {v: set(nodes) - {v} for v in nodes}
    sepsets, n_tests, n_abstain, cache = {}, 0, 0, {}
    for level in range(max_order + 1):
        snap = {v: set(adj[v]) for v in nodes}
        if all(len(snap[v]) - 1 < level for v in nodes):
            break
        for x in nodes:
            for y in sorted(snap[x]):
                if y not in adj[x]:
                    continue
                for S in itertools.combinations(sorted(snap[x] - {y}), level):
                    key = (frozenset((x, y)), frozenset(S))
                    if key not in cache:
                        cache[key] = tester(x, y, S)
                        n_tests += 1
                        n_abstain += cache[key] == ABSTAIN
                    if cache[key] != REJECT:
                        adj[x].discard(y); adj[y].discard(x)
                        sepsets[frozenset((x, y))] = S
                        break
    edges = {frozenset((x, y)) for x in nodes for y in adj[x]}
    return edges, dict(n_tests=n_tests, n_abstain=n_abstain, sepsets=sepsets)


def skeleton_metrics(est: set, true: set, n_nodes: int) -> dict:
    tp = len(est & true); fp = len(est - true); fn = len(true - est)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, shd=fp + fn, precision=prec, recall=rec, f1=f1,
                n_edges=len(est))
