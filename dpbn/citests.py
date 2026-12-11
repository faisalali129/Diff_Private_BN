"""Release of one CI table and the two private G^2 tests compared in the paper.

A CI table for H0: X _||_ Y | S has shape (s, r, c): one r x c table per configuration of S
(s = 1 when S is empty).  All functions work on a batch: arrays of shape (B, s, r, c).

Decisions are coded  1 = Reject,  0 = Fail to reject,  -1 = Abstain
(abstention is treated as Fail to reject by a structure learner and reported separately).

Rule of five (Algorithms 1-2 of the revision): a stratum is used only if all its *expected*
counts are >= min_expected; strata that fail are dropped, and the test abstains when no
stratum is left.  df = sum over used strata of (r-1)(c-1).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2

from .mechanisms import Mechanism
from .postprocess import postprocess

REJECT, FAIL, ABSTAIN = 1, 0, -1


def g2_stratified(T: np.ndarray, min_expected: float = 5.0):
    """Stratified G^2 statistic. T: (B, s, r, c). Returns (G2, df, abstain) each of shape (B,).

    min_expected > 0 : rule of five of the paper -- a stratum is used only if all its expected
                       counts are >= min_expected (strata failing it are dropped).
    min_expected = 0 : use every stratum; df counts only non-empty rows/columns of each stratum.
    min_expected < 0 : pcalg-style heuristic (gSquareDis): use every stratum as for 0, but
                       abstain when the total count is below |min_expected| * df
                       (min_expected = -10 reproduces pcalg's n < 10 df rule).
    """
    T = np.asarray(T, float)
    R = T.sum(3)
    C = T.sum(2)
    Ns = T.sum((2, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        E = R[..., :, None] * C[..., None, :] / Ns[..., None, None]
        term = np.where(T > 0, T * np.log(T / E), 0.0)
    Gs = 2.0 * np.nan_to_num(term).sum((2, 3))
    Gs = np.maximum(Gs, 0.0)
    keep = Ns > 0
    if min_expected > 0:
        keep &= np.nan_to_num(E, nan=-1.0).min((2, 3)) >= min_expected
    dfs = np.clip((R > 0).sum(2) - 1, 0, None) * np.clip((C > 0).sum(2) - 1, 0, None)
    keep &= dfs > 0
    G = (Gs * keep).sum(1)
    df = (dfs * keep).sum(1)
    ab = df == 0
    if min_expected < 0:
        ab |= Ns.sum(1) < (-min_expected) * df
    return G, df, ab


def release(T: np.ndarray, mech: Mechanism, gamma: float, rng: np.random.Generator):
    """Add noise to each table in the batch and post-process it.

    Returns (T_tilde, N_used) where N_used is the true N (N public) or the noisy total."""
    T = np.asarray(T, float)
    N = T.reshape(T.shape[0], -1).sum(1)
    Tn = T + mech.noise(T.shape, rng)
    if mech.n_public:
        Nu = N
    else:
        Nu = np.maximum(Tn.reshape(T.shape[0], -1).sum(1), 1.0)
    if mech.eps == math.inf:
        return T.copy(), Nu
    return postprocess(Tn, Nu, gamma), Nu


def naive_test(Tt: np.ndarray, alpha: float = 0.05, min_expected: float = 5.0):
    """Compare the noisy G^2 with the chi^2 critical value (ignores the noise)."""
    G, df, ab = g2_stratified(Tt, min_expected)
    crit = chi2.ppf(1 - alpha, np.maximum(df, 1))
    dec = np.where(ab, ABSTAIN, np.where(G >= crit, REJECT, FAIL))
    return dec, G, df


def mc_test(Tt: np.ndarray, N_used: np.ndarray, mech: Mechanism, gamma: float,
            rng: np.random.Generator, alpha: float = 0.05, m: int = 200,
            min_expected: float = 5.0, chunk: int = 64):
    """Noise-aware Monte Carlo G^2 test (Algorithm 3 of the revision, after Gaboardi et al. 2016).

    For each released table: fit the null X _||_ Y | S on T~, draw m tables from the fitted
    null (sampling noise), release each with the same mechanism and post-processing
    (privacy noise), and reject if the observed statistic exceeds the
    ceil((m+1)(1-alpha))-th smallest replicate statistic.
    """
    Tt = np.asarray(Tt, float)
    B, s, r, c = Tt.shape
    k = math.ceil((m + 1) * (1 - alpha))
    assert k <= m, "need m >= ceil(1/alpha) - 1 replicates"
    G_obs, df, ab = g2_stratified(Tt, min_expected)
    thr = np.zeros(B)
    R = Tt.sum(3); C = Tt.sum(2); Ns = Tt.sum((2, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        P = R[..., :, None] * C[..., None, :] / np.where(Ns > 0, Ns, 1)[..., None, None]
    P = P.reshape(B, -1)
    P = np.clip(P, 0, None)
    P /= np.where(P.sum(1, keepdims=True) > 0, P.sum(1, keepdims=True), 1)
    nrep = np.maximum(np.rint(N_used), 1).astype(np.int64)
    for a in range(0, B, chunk):
        b = min(B, a + chunk)
        idx = np.flatnonzero(~ab[a:b]) + a
        if idx.size == 0:
            continue
        pv = P[idx]
        S = rng.multinomial(nrep[idx][:, None], pv[:, None, :], size=(idx.size, m)).astype(float)
        S = S.reshape(idx.size * m, s, r, c)
        St, _ = release(S, mech, gamma, rng)   # replicate N = N_used (public) or its own noisy total
        Gr, _, _ = g2_stratified(St, min_expected)
        Gr = np.sort(Gr.reshape(idx.size, m), axis=1)
        thr[idx] = Gr[:, k - 1]
    dec = np.where(ab, ABSTAIN, np.where(G_obs > thr, REJECT, FAIL))
    return dec, G_obs, thr


def rates(dec: np.ndarray) -> dict:
    n = dec.size
    return dict(reject=float((dec == REJECT).mean()), abstain=float((dec == ABSTAIN).mean()), n=n)
