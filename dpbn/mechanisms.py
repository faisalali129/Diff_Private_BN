"""Noise mechanisms for releasing one contingency table (histogram query).

Adjacency (experiment E5 in the revision) -- state it once and keep it consistent:

* ``substitution`` (bounded DP, N public): changing one record moves one unit of count
  from one cell to another, so the L1 sensitivity of the table is 2 and the L2 sensitivity
  is sqrt(2).  Post-processing may use the true N.
* ``addremove`` (unbounded DP): adding/removing a record changes one cell by 1, so the L1
  and L2 sensitivity are 1, but N is itself private.  Post-processing uses the noisy total.
* ``legacy``: Laplace scale 1/eps with the true N, which is what the submitted paper did.
  Under substitution adjacency this is (2*eps)-DP; it is kept only to reproduce the
  submitted numbers and to show the size of the discrepancy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

ADJACENCIES = ("substitution", "addremove", "legacy")
KINDS = ("laplace", "geometric", "gaussian")


def analytic_gaussian_sigma(eps: float, delta: float, l2: float) -> float:
    """Smallest sigma for which the Gaussian mechanism is (eps, delta)-DP
    (analytic Gaussian mechanism, Balle & Wang, ICML 2018, Thm. 8), by bisection."""
    def dlt(s):
        a = l2 / (2 * s); b = eps * s / l2
        return norm.cdf(a - b) - math.exp(eps) * norm.cdf(-a - b)
    lo, hi = 1e-6 * l2, 1.0 * l2
    while dlt(hi) > delta:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if dlt(mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


@dataclass(frozen=True)
class Mechanism:
    eps: float
    kind: str = "laplace"
    adjacency: str = "substitution"
    delta: float = 1e-6          # only for the Gaussian mechanism

    def __post_init__(self):
        assert self.kind in KINDS and self.adjacency in ADJACENCIES

    @property
    def l1(self) -> float:
        return {"substitution": 2.0, "addremove": 1.0, "legacy": 1.0}[self.adjacency]

    @property
    def l2(self) -> float:
        return {"substitution": math.sqrt(2.0), "addremove": 1.0, "legacy": 1.0}[self.adjacency]

    @property
    def n_public(self) -> bool:
        return self.adjacency != "addremove"

    @property
    def scale(self) -> float:
        """Laplace scale b, geometric parameter's equivalent scale, or Gaussian sigma."""
        if math.isinf(self.eps):
            return 0.0
        if self.kind == "gaussian":
            return analytic_gaussian_sigma(self.eps, self.delta, self.l2)
        return self.l1 / self.eps

    @property
    def variance(self) -> float:
        """Per-cell noise variance."""
        if math.isinf(self.eps):
            return 0.0
        if self.kind == "laplace":
            return 2 * self.scale ** 2
        if self.kind == "geometric":
            a = math.exp(-self.eps / self.l1)
            return 2 * a / (1 - a) ** 2
        return self.scale ** 2

    def noise(self, shape, rng: np.random.Generator) -> np.ndarray:
        if math.isinf(self.eps):
            return np.zeros(shape)
        if self.kind == "laplace":
            return rng.laplace(0.0, self.scale, size=shape)
        if self.kind == "geometric":   # two-sided geometric, P(k) ~ a^|k|, a = exp(-eps/Delta1)
            a = math.exp(-self.eps / self.l1)
            return (rng.geometric(1 - a, size=shape) - rng.geometric(1 - a, size=shape)).astype(float)
        return rng.normal(0.0, self.scale, size=shape)

    def label(self) -> str:
        return f"{self.kind}/{self.adjacency}/eps={self.eps:g}"
