"""One simulation setting: draw tables from a known population model, release, test.

Used by E1-E6 and E8.  A job is a plain dict so it can be sent to worker processes.
"""
from __future__ import annotations

import numpy as np

from common import ALPHA, M_REPLICATES, MIN_EXPECTED
from dpbn.citests import ABSTAIN, REJECT, g2_stratified, mc_test, naive_test, release
from dpbn.mechanisms import Mechanism
from dpbn.stats import wilson


def simulate(job: dict) -> dict:
    """job keys: case (dict from hypotheses_*.json), N, eps, trials, seed,
    optional: kind, adjacency, gamma, min_expected, m, tests ('naive','mc'), fixed (bool)."""
    rng = np.random.default_rng(job["seed"])
    c = job["case"]
    P = np.asarray(c["P"], float)
    shape = tuple(c["shape"])
    N, trials = int(job["N"]), int(job["trials"])
    mech = Mechanism(float(job["eps"]), job.get("kind", "laplace"), job.get("adjacency", "substitution"),
                     job.get("delta", 1e-6))
    gamma = job.get("gamma", 1.0)
    me = job.get("min_expected", MIN_EXPECTED)
    m = job.get("m", M_REPLICATES)
    tests = job.get("tests", ("naive", "mc"))

    if job.get("fixed"):
        # decision-reversal setting: one table T held fixed, only the privacy noise varies
        T0 = rng.multinomial(N, P.ravel()).reshape(shape).astype(float)
        T = np.repeat(T0[None], trials, 0)
    else:
        T = rng.multinomial(N, P.ravel(), size=trials).reshape((trials,) + shape).astype(float)

    d_np, G_np, _ = naive_test(T, ALPHA, me)               # non-private decision on the same T
    Tt, Nu = release(T, mech, gamma, rng)
    out = dict(id=c["id"], kind_h=c["kind"], label=c["label"], cells=c["cells"], df_pop=c["df"],
               cmi=c["cmi"], N=N, eps=mech.eps, mech=mech.kind, adjacency=mech.adjacency, gamma=gamma,
               trials=trials, min_expected=me, nbar=N / c["cells"])
    out["nonprivate_reject"] = float((d_np == REJECT).mean())
    # rule-free statistic for the theory checks (E6): mean of noisy G^2 over all strata
    G0, df0, _ = g2_stratified(Tt, 0.0)
    Gt0, dft0, _ = g2_stratified(T, 0.0)
    out["mean_G2_noisy"] = float(G0.mean())
    out["mean_G2_true"] = float(Gt0.mean())
    out["mean_df_true"] = float(dft0.mean())
    if "naive" in tests:
        d, G, _ = naive_test(Tt, ALPHA, me)
        k = int((d == REJECT).sum())
        lo, hi = wilson(k, trials)
        out.update(naive_reject=k / trials, naive_lo=float(lo), naive_hi=float(hi),
                   naive_abstain=float((d == ABSTAIN).mean()))
        if job.get("fixed"):
            out["fixed_G2_true"] = float(G_np[0])
            out["naive_reversal"] = float((d != d_np).mean())
            out["naive_reversal_strict"] = float(((d == REJECT) != (d_np == REJECT)).mean())
            out["_G_samples"] = G.astype(np.float32)
    if "mc" in tests:
        d, _, _ = mc_test(Tt, Nu, mech, gamma, rng, ALPHA, m, me)
        k = int((d == REJECT).sum())
        lo, hi = wilson(k, trials)
        out.update(mc_reject=k / trials, mc_lo=float(lo), mc_hi=float(hi),
                   mc_abstain=float((d == ABSTAIN).mean()))
    return out


def to_frame(rows):
    import pandas as pd
    return pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
