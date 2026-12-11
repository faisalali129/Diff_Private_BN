"""E1 (setup): choose CI hypotheses whose truth is known from the DAG.

H0 cases: X _||_ Y | S implied by d-separation (marginal, local-Markov, and two-variable
separating sets), chosen to span table sizes from 2x2 up to stratified tables with
~200 cells.  H1 cases: arcs P -> C tested marginally and given the other parents of C,
chosen to span effect sizes (conditional mutual information).

For every case the exact population table P(S, X, Y) is computed from the CPTs, so tables
under H0/H1 can be drawn as Multinomial(N, P) -- identical in distribution to forward
sampling N records and tabulating them.

Survey network: the hypotheses proposed in the revision (Section 5.2 action note).
"""
import itertools
import json
import os

import numpy as np

from common import RESULTS, parser
from dpbn.bn import load
from dpbn.stats import cramers_v, mutual_information


def case(net, x, y, S, kind):
    S = list(S)
    P = net.marginal(S + [x, y])
    r, c = net.card(x), net.card(y)
    P = P.reshape(-1, r, c)
    s = P.shape[0]
    Ps = P.sum((1, 2))
    Q = P / np.where(Ps > 0, Ps, 1)[:, None, None]
    pos = bool(all((Q[k].sum(1) > 0).all() and (Q[k].sum(0) > 0).all() for k in range(s)))
    # smallest expected-cell probability under the independence fit (drives the rule of five)
    E = Ps[:, None, None] * Q.sum(2)[:, :, None] * Q.sum(1)[:, None, :]
    lab = f"{x} ⊥ {y}" + (f" | {','.join(S)}" if S else "") if kind == "H0" else \
          f"{x} — {y}" + (f" | {','.join(S)}" if S else "")
    return dict(kind=kind, x=x, y=y, S=S, shape=[s, r, c], cells=int(s * r * c),
                df=int(s * (r - 1) * (c - 1)), P=P.tolist(),
                cmi=mutual_information(P), cramers_v=cramers_v(P),
                min_cell_prob=float(E[E > 0].min()), margins_positive=pos, label=lab)


def _diverse_pick(pool, used, max_use=3):
    for h in sorted(pool, key=lambda h: (-h.get("nontrivial", False), -h["min_cell_prob"])):
        if used.get(h["x"], 0) < max_use and used.get(h["y"], 0) < max_use:
            used[h["x"]] = used.get(h["x"], 0) + 1
            used[h["y"]] = used.get(h["y"], 0) + 1
            return h
    return None


def select_insurance(net, max_cells=250, max_s=2, min_prob=1e-4):
    """min_prob: smallest expected-cell probability allowed, so that the rule of five can be met
    at N = 5 / min_prob = 50,000 (Insurance has many rare categories; conditional CI tables
    are sparse)."""
    nodes = net.nodes
    skel = net.skeleton()
    h0 = []
    for x, y in itertools.combinations(nodes, 2):
        if frozenset((x, y)) in skel:
            continue
        cands = []
        if net.dsep(x, y):
            cands.append(())
        for a, b in ((x, y), (y, x)):
            if a not in net.descendants(b):          # local Markov: b _||_ nondesc | Pa(b)
                cands.append(tuple(net.parents[b]))
        for z in nodes:                              # single-variable separators
            if z not in (x, y) and net.dsep(x, y, (z,)):
                cands.append((z,))
        for S in set(cands):
            if len(S) <= max_s and net.dsep(x, y, S):
                cells = np.prod(net.cards(list(S))) * net.card(x) * net.card(y)
                if cells <= max_cells:
                    h0.append((x, y, S))
    h0 = [case(net, *t, "H0") for t in h0]
    h0 = [h for h in h0 if h["margins_positive"] and h["min_cell_prob"] >= min_prob / 2]
    for h in h0:   # conditioning on S matters (X, Y are NOT marginally independent)
        h["nontrivial"] = bool(h["S"]) and not net.dsep(h["x"], h["y"])
    # one marginal and one conditional case per size bin, densest first, no variable used > 3 times
    bins = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 250)]
    chosen, used = [], {}
    for lo, hi in bins:
        for marg in (True, False):
            pool = [h for h in h0 if lo < h["cells"] <= hi and (len(h["S"]) == 0) == marg]
            dense = [h for h in pool if h["min_cell_prob"] >= min_prob]
            mu = 3 if hi <= 32 else 99      # large tables are rare: no diversity cap there
            h = _diverse_pick(dense, used, mu) or _diverse_pick(pool, used, mu)   # fallback: min_prob / 2
            if h:
                chosen.append(h)
    # H1: arcs, marginal and given the other parents; spread over CMI quantiles
    h1 = []
    for p, ch in net.arcs():
        others = [q for q in net.parents[ch] if q != p]
        for S in ([], others) if others else ([],):
            cells = np.prod(net.cards(S)) * net.card(p) * net.card(ch)
            if len(S) <= max_s and cells <= max_cells:
                h1.append(case(net, p, ch, S, "H1"))
    h1 = [h for h in h1 if h["cmi"] > 1e-4 and h["min_cell_prob"] >= min_prob]
    h1.sort(key=lambda h: h["cmi"])
    idx = np.unique(np.round(np.quantile(np.arange(len(h1)), np.linspace(0, 1, 8))).astype(int))
    chosen_h1 = [h1[i] for i in idx]
    return chosen, chosen_h1


def select_survey(net):
    H0 = [("O", "R", ["E"]), ("A", "S", []), ("A", "T", ["E"]), ("E", "T", ["O", "R"])]
    H1 = [("A", "E", []), ("S", "E", []), ("O", "T", []), ("R", "T", [])]
    for x, y, S in H0:
        assert net.dsep(x, y, S)
    return [case(net, x, y, S, "H0") for x, y, S in H0], [case(net, x, y, S, "H1") for x, y, S in H1]


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    net = load(args.network)
    h0, h1 = select_insurance(net) if args.network == "insurance" else select_survey(net)
    allc = []
    for i, h in enumerate(h0):
        h["id"] = f"H0-{i+1}"; allc.append(h)
    for i, h in enumerate(h1):
        h["id"] = f"H1-{i+1}"; allc.append(h)
    json.dump(allc, open(os.path.join(RESULTS, f"hypotheses_{args.network}.json"), "w"), indent=1)
    print(f"{'id':6} {'shape':12} {'cells':>5} {'df':>4} {'CMI':>8} {'V':>6} {'minp':>9}  label")
    for h in allc:
        print(f"{h['id']:6} {str(h['shape']):12} {h['cells']:5d} {h['df']:4d} {h['cmi']:8.4f} "
              f"{h['cramers_v']:6.3f} {h['min_cell_prob']:9.2e}  {h['label']}")
