"""Post-processing of a noisy table (Equation (pp) of the revised manuscript):

    T~ = argmin_x (1-gamma)||T' - x||_1 + gamma ||T' - x||_2^2   s.t.  sum x = N, x >= 0.

gamma = 1 is the Euclidean projection onto the scaled simplex (closed form, sort based).
0 < gamma < 1 is solved exactly through its dual: for a multiplier lambda on the sum
constraint each cell has the closed-form minimiser

    x_i(lambda) = max(0, v_i - (lambda - (1-gamma)) / (2 gamma))   if lambda >  1-gamma
                = max(0, v_i - (lambda + (1-gamma)) / (2 gamma))   if lambda < -(1-gamma)
                = max(0, v_i)                                       otherwise,

which is non-increasing in lambda, so lambda is found by bisection on sum_i x_i = N.
Everything is vectorised over leading batch dimensions.
"""
from __future__ import annotations

import numpy as np


def project_simplex(V: np.ndarray, N) -> np.ndarray:
    """Euclidean projection of each row of V (shape (B, m)) onto {x >= 0, sum x = N_b}."""
    V = np.asarray(V, float)
    B, m = V.shape
    N = np.broadcast_to(np.asarray(N, float), (B,))
    U = -np.sort(-V, axis=1)
    css = np.cumsum(U, axis=1) - N[:, None]
    ind = np.arange(1, m + 1)
    cond = U - css / ind > 0
    rho = m - 1 - np.argmax(cond[:, ::-1], axis=1)
    theta = css[np.arange(B), rho] / (rho + 1)
    return np.maximum(V - theta[:, None], 0.0)


def _x_of_lambda(V, lam, gamma):
    g1 = 1.0 - gamma
    lam = lam[:, None]
    shift = np.where(lam > g1, (lam - g1), np.where(lam < -g1, (lam + g1), 0.0)) / (2 * gamma)
    return np.maximum(V - shift, 0.0)


def project_mixed(V: np.ndarray, N, gamma: float, iters: int = 80) -> np.ndarray:
    V = np.asarray(V, float)
    B, m = V.shape
    N = np.broadcast_to(np.asarray(N, float), (B,))
    g1 = 1.0 - gamma
    span = np.abs(V).max(1) + N + 1.0
    lo = -g1 - 2 * gamma * span          # sum(x(lo)) >= N
    hi = g1 + 2 * gamma * span           # sum(x(hi)) == 0 <= N
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = _x_of_lambda(V, mid, gamma).sum(1)
        big = s > N
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    X = _x_of_lambda(V, 0.5 * (lo + hi), gamma)
    # remove the residual bisection error (O(2^-iters)) on the positive cells
    s = X.sum(1, keepdims=True)
    return np.where(s > 0, X * (N[:, None] / np.where(s > 0, s, 1.0)), X)


def postprocess(Tn: np.ndarray, N, gamma: float = 1.0) -> np.ndarray:
    """Post-process noisy tables. Tn has shape (B, *table_shape); returns same shape."""
    Tn = np.asarray(Tn, float)
    shp = Tn.shape
    V = Tn.reshape(shp[0], -1)
    if gamma >= 1.0:
        X = project_simplex(V, N)
    elif gamma > 0.0:
        X = project_mixed(V, N, gamma)
    else:
        raise ValueError("gamma must be in (0, 1]")
    return X.reshape(shp)
