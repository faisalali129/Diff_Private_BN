"""Small statistical helpers."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def wilson(k, n, level: float = 0.95):
    """Wilson score interval for a binomial proportion k/n. Works on arrays."""
    k = np.asarray(k, float); n = np.asarray(n, float)
    z = norm.ppf(0.5 + level / 2)
    p = np.where(n > 0, k / np.where(n > 0, n, 1), np.nan)
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return centre - half, centre + half


def mutual_information(P: np.ndarray) -> float:
    """Conditional mutual information I(X;Y|S) (nats) of a population table P with shape (s, r, c)."""
    P = P / P.sum()
    Ps = P.sum((1, 2), keepdims=True)
    Pxs = P.sum(2, keepdims=True)
    Pys = P.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(P > 0, P * np.log(P * Ps / (Pxs * Pys)), 0.0)
    return float(np.nan_to_num(t).sum())


def cramers_v(P: np.ndarray) -> float:
    """Average (over strata, weighted by P(s)) Cramer's V of a population table (s, r, c)."""
    P = P / P.sum()
    out = 0.0
    for Pst in P:
        w = Pst.sum()
        if w <= 0:
            continue
        Q = Pst / w
        a = Q.sum(1); b = Q.sum(0)
        E = np.outer(a, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            x2 = np.nansum(np.where(E > 0, (Q - E) ** 2 / E, 0.0))
        k = min((a > 0).sum(), (b > 0).sum()) - 1
        out += w * (np.sqrt(x2 / k) if k > 0 else 0.0)
    return float(out)


def predicted_noise_term(P: np.ndarray, N: float, var: float) -> float:
    """First-order mean inflation of the post-processed G^2 (Proposition 2 of the revision),
    generalised to a stratified table that is projected as a whole (global centring over all
    M = s*r*c cells).  P: population table (s, r, c) satisfying X _||_ Y | S; var: per-cell
    noise variance.  For one stratum this reduces exactly to Equation (infl).

    For stratum s with conditional margins b (rows) and a (cols):
        sum_ij [u_i w_j - W_ij^2 / M] / (b_i a_j) * var / N_s,
    with u_i = (1-b_i)^2 + (r-1) b_i^2, w_j likewise, W_ij = (1 - r b_i)(1 - c a_j).
    Returns nan if some stratum has a zero margin (the formula then does not apply).
    """
    P = P / P.sum()
    s, r, c = P.shape
    M = s * r * c
    tot = 0.0
    for Pst in P:
        ps = Pst.sum()
        Q = Pst / ps
        b = Q.sum(1); a = Q.sum(0)
        if (b <= 0).any() or (a <= 0).any():
            return float("nan")
        u = (1 - b) ** 2 + (r - 1) * b ** 2
        w = (1 - a) ** 2 + (c - 1) * a ** 2
        W = np.outer(1 - r * b, 1 - c * a)
        tot += var / (N * ps) * ((np.outer(u, w) - W ** 2 / M) / np.outer(b, a)).sum()
    return float(tot)
