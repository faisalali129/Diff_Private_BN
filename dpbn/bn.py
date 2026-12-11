"""Discrete Bayesian networks: BIF parsing, exact marginals, forward sampling, d-separation.

Self-contained (NumPy only) so the experiments do not depend on pgmpy/bnlearn at run time.
The .bif files in ../data are the bnlearn repository versions of the networks
(Insurance: Binder et al. 1997, 27 nodes, 52 arcs; Survey: Scutari & Denis 2021, 6 nodes).
"""
from __future__ import annotations

import itertools
import re
import string
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Network:
    nodes: list[str]                      # topological order
    states: dict[str, list[str]]
    parents: dict[str, list[str]]
    cpt: dict[str, np.ndarray]            # cpt[v] has shape (*card(parents), card(v))
    name: str = "network"
    _children: dict[str, list[str]] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ basics
    def card(self, v: str) -> int:
        return len(self.states[v])

    def cards(self, vs) -> tuple[int, ...]:
        return tuple(self.card(v) for v in vs)

    def index(self, v: str) -> int:
        return self.nodes.index(v)

    def children(self, v: str) -> list[str]:
        if not self._children:
            ch = {u: [] for u in self.nodes}
            for u in self.nodes:
                for p in self.parents[u]:
                    ch[p].append(u)
            self._children = ch
        return self._children[v]

    def arcs(self) -> list[tuple[str, str]]:
        return [(p, v) for v in self.nodes for p in self.parents[v]]

    def skeleton(self) -> set[frozenset]:
        return {frozenset(a) for a in self.arcs()}

    def ancestors(self, vs) -> set[str]:
        out, stack = set(), list(vs)
        while stack:
            v = stack.pop()
            if v in out:
                continue
            out.add(v)
            stack.extend(self.parents[v])
        return out

    def descendants(self, v: str) -> set[str]:
        out, stack = set(), [v]
        while stack:
            u = stack.pop()
            for c in self.children(u):
                if c not in out:
                    out.add(c)
                    stack.append(c)
        return out

    # ---------------------------------------------------------- d-separation
    def dsep(self, x: str, y: str, S=()) -> bool:
        """True iff x and y are d-separated given S (moralised ancestral graph criterion)."""
        S = set(S)
        anc = self.ancestors({x, y} | S)
        adj = {v: set() for v in anc}
        for v in anc:
            ps = [p for p in self.parents[v] if p in anc]
            for p in ps:
                adj[v].add(p); adj[p].add(v)
            for p, q in itertools.combinations(ps, 2):   # marry parents
                adj[p].add(q); adj[q].add(p)
        seen, stack = {x}, [x]
        while stack:
            u = stack.pop()
            if u == y:
                return False
            for w in adj[u]:
                if w not in seen and w not in S:
                    seen.add(w); stack.append(w)
        return True

    # ------------------------------------------------------- exact marginals
    def marginal(self, query) -> np.ndarray:
        """Exact joint P(query) as an array with axes in the order of `query`.

        Uses einsum over all CPT factors restricted to the ancestral set of the query
        (non-ancestors sum out to one), with an optimised contraction order.
        """
        query = list(query)
        anc = [v for v in self.nodes if v in self.ancestors(query)]
        letters = {v: ch for v, ch in zip(anc, string.ascii_letters)}
        if len(anc) > len(string.ascii_letters):
            raise ValueError("too many variables")
        # variable elimination with a greedy min-size order
        factors = [(tuple(self.parents[v]) + (v,), self.cpt[v]) for v in anc]
        elim = [v for v in anc if v not in query]
        while elim:
            def cost(v):
                scope = set().union(*[set(f[0]) for f in factors if v in f[0]]) - {v}
                return np.prod([self.card(u) for u in scope]) if scope else 1
            v = min(elim, key=cost)
            elim.remove(v)
            use = [f for f in factors if v in f[0]]
            rest = [f for f in factors if v not in f[0]]
            scope = []
            for f in use:
                scope += [u for u in f[0] if u not in scope and u != v]
            expr = ",".join("".join(letters[u] for u in f[0]) for f in use) + "->" + \
                   "".join(letters[u] for u in scope)
            factors = rest + [(tuple(scope), np.einsum(expr, *[f[1] for f in use]))]
        scope_all = []
        for f in factors:
            scope_all += [u for u in f[0] if u not in scope_all]
        expr = ",".join("".join(letters[u] for u in f[0]) for f in factors) + "->" + \
               "".join(letters[v] for v in query)
        P = np.einsum(expr, *[f[1] for f in factors], optimize=True)
        return P / P.sum()

    # ---------------------------------------------------------- forward sampling
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Forward (ancestral) sampling. Returns int array (n, len(nodes)), columns in self.nodes order."""
        out = np.empty((n, len(self.nodes)), dtype=np.int16)
        col = {v: i for i, v in enumerate(self.nodes)}
        for v in self.nodes:
            ps = self.parents[v]
            k = self.card(v)
            table = self.cpt[v].reshape(-1, k)
            if ps:
                idx = np.ravel_multi_index(tuple(out[:, col[p]] for p in ps), self.cards(ps))
                rows = table[idx]
            else:
                rows = np.broadcast_to(table[0], (n, k))
            cum = np.cumsum(rows, axis=1)
            u = rng.random(n)[:, None] * cum[:, -1:]
            out[:, col[v]] = np.minimum((u > cum).sum(1), k - 1)
        return out


# ---------------------------------------------------------------------- BIF I/O
_VAR = re.compile(r"variable\s+(\S+)\s*\{\s*type\s+discrete\s*\[\s*(\d+)\s*\]\s*\{([^}]*)\}", re.S)
_PROB = re.compile(r"probability\s*\(\s*([^)]*)\)\s*\{(.*?)\}", re.S)


def read_bif(path: str, name: str | None = None) -> Network:
    txt = open(path).read()
    states = {}
    for v, k, sts in _VAR.findall(txt):
        s = [t.strip() for t in sts.split(",")]
        assert len(s) == int(k), (v, s)
        states[v] = s
    parents, cpt = {}, {}
    for head, body in _PROB.findall(txt):
        if "|" in head:
            child, ps = head.split("|")
            child = child.strip(); ps = [p.strip() for p in ps.split(",")]
        else:
            child, ps = head.strip(), []
        k = len(states[child])
        arr = np.zeros(tuple(len(states[p]) for p in ps) + (k,))
        for line in body.strip().split(";"):
            line = line.strip()
            if not line:
                continue
            if line.startswith("table"):
                vals = np.array([float(x) for x in line[5:].replace(",", " ").split()])
                if ps:   # 'table' rows for conditional CPTs: not used by these networks
                    raise NotImplementedError(f"'table' syntax for conditional CPT of {child}")
                arr = vals
                continue
            m = re.match(r"\(([^)]*)\)\s*(.*)", line, re.S)
            cfg = [c.strip() for c in m.group(1).split(",")]
            vals = [float(x) for x in m.group(2).replace(",", " ").split()]
            ix = tuple(states[p].index(c) for p, c in zip(ps, cfg))
            arr[ix] = vals
        parents[child] = ps
        cpt[child] = arr
    # topological order
    order, done = [], set()
    while len(order) < len(states):
        progressed = False
        for v in states:
            if v not in done and all(p in done for p in parents[v]):
                order.append(v); done.add(v); progressed = True
        if not progressed:
            raise ValueError("cycle in BIF")
    for v in order:   # normalise rows defensively
        s = cpt[v].sum(-1, keepdims=True)
        assert np.allclose(s, 1, atol=1e-3), f"CPT of {v} does not sum to one"
        cpt[v] = cpt[v] / s
    return Network(order, states, parents, cpt, name=name or path.split("/")[-1].split(".")[0])


def load(name: str, data_dir: str | None = None) -> Network:
    import os
    data_dir = data_dir or os.path.join(os.path.dirname(__file__), "..", "data")
    return read_bif(os.path.join(data_dir, f"{name}.bif"), name)


def contingency(data: np.ndarray, cols, cards) -> np.ndarray:
    """Count table of the columns `cols` of an integer data matrix; shape = cards."""
    idx = np.ravel_multi_index(tuple(data[:, c] for c in cols), cards)
    return np.bincount(idx, minlength=int(np.prod(cards))).reshape(cards).astype(float)
