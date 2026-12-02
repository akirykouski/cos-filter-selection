"""Independent reference-price checks for COS-labelled option datasets.

The existing dataset uses one high-order filtered COS price as its reference.
This module provides a deliberately independent check based on a damped
Carr--Madan Fourier integral, evaluated by adaptive quadrature rather than an
FFT grid.
It is intended as a *label eligibility gate*, not as a competitor in the ML
experiment:

1. Check that filtered COS is stable under both N and the truncation width L.
2. Check that the Fourier inversion is stable as its finite integration bound
   is enlarged.
3. Retain a row only if the two independently converged prices agree within a
   small fraction of the labelling tolerance.

Minimal integration into ``build_dataset.py`` looks like::

    from dual_oracle import dual_oracle_check
    audit = dual_oracle_check(chf, cumulants, S0, K, T, r, q, tol=1e-6)
    if not audit.accepted:
        return None                 # or retain a labelled exclusion record
    reference_price = audit.fourier_price

The Fourier inversion does not reconstruct a density or use a cosine basis, so
agreement with COS protects against method-specific truncation bias.  It is
still numerical, not an analytic exact price; every stability diagnostic is
therefore returned and must be reported with the final dataset.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad

from cos_filters import cos_put_price


@dataclass(frozen=True)
class DualOracleResult:
    """Price estimates and all eligibility diagnostics for one contract."""

    cos_price: float
    fourier_price: float
    cos_n_delta: float
    cos_l_delta: float
    fourier_tail_delta: float
    oracle_disagreement: float
    cos_stable: bool
    fourier_stable: bool
    agreement_ok: bool
    finite: bool
    integration_warnings: int
    accepted: bool
    cos_N: int
    cos_L: float
    fourier_u_max: float
    fourier_alpha: float

    def to_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


def adaptive_fourier_put_price(
    chf, *, S0: float, K: float, T: float, r: float, q: float = 0.0,
    u_ladder: tuple[float, ...] = (50.0, 100.0, 200.0),
    alpha: float = 0.25,
    epsabs: float = 1e-10, epsrel: float = 1e-10, limit: int = 800,
    tail_target: float | None = None, max_u: float = 6400.0,
) -> tuple[float, float, int, float]:
    """Price a put by adaptive damped Carr--Madan inversion with a tail check.

    Returns ``(price, final_tail_delta, integration_warning_count, final_u)``.
    If ``tail_target`` is supplied, the upper bound doubles until the latest
    change is at most that value or ``max_u`` is reached.  The change remains a
    convergence diagnostic, not a formal bound on the infinite-tail error.

    ``alpha`` must stay inside the model's positive moment strip.  The default
    0.25 is deliberately conservative for the VG, CGMY and NIG sampling ranges
    used by this repository.  Unlike the fixed-grid FFT comparator, the
    integration bound is enlarged and checked for every contract.
    """
    if len(u_ladder) < 2 or any(b <= 0.0 for b in u_ladder):
        raise ValueError("u_ladder must contain at least two positive bounds")
    if tuple(sorted(u_ladder)) != tuple(u_ladder):
        raise ValueError("u_ladder must be increasing")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")

    log_strike = math.log(K / S0)
    moment = complex(chf(-1j * (alpha + 1.0)))
    if not (math.isfinite(moment.real) and math.isfinite(moment.imag)):
        raise ValueError("damping moment lies outside the characteristic-function strip")

    def integrand(u: float) -> float:
        denom = (alpha * alpha + alpha - u * u) + 1j * (2.0 * alpha + 1.0) * u
        transformed = math.exp(-r * T) * chf(u - 1j * (alpha + 1.0)) / denom
        return float(np.real(np.exp(-1j * u * log_strike) * transformed))

    prices: list[float] = []
    warning_count = 0
    bounds = list(u_ladder)
    cursor = bounds[-1]
    while tail_target is not None and cursor < max_u:
        bounds.append(min(max_u, 2.0 * cursor))
        cursor = bounds[-1]
    for u_max in bounds:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", IntegrationWarning)
            integral, _ = quad(
                integrand, 0.0, u_max, epsabs=epsabs, epsrel=epsrel,
                limit=limit,
            )
        warning_count += sum(issubclass(w.category, IntegrationWarning) for w in caught)
        call = S0 * math.exp(-alpha * log_strike) * integral / math.pi
        put = call - S0 * math.exp(-q * T) + K * math.exp(-r * T)
        prices.append(float(put))
        if tail_target is not None and len(prices) >= 2:
            if abs(prices[-1] - prices[-2]) <= tail_target:
                break
    return prices[-1], abs(prices[-1] - prices[-2]), warning_count, bounds[len(prices) - 1]


def high_order_cos_price(
    chf, cumulants, *, S0: float, K: float, T: float, r: float,
    q: float = 0.0, n_ladder: tuple[int, ...] = (4096, 8192, 16384),
    l_ladder: tuple[float, ...] = (10.0, 12.0, 14.0),
    filter_name: str = "exp_p6",
) -> tuple[float, float, float]:
    """Return a high-order COS estimate and N/L sensitivity diagnostics."""
    if len(n_ladder) < 2 or len(l_ladder) < 2:
        raise ValueError("both COS ladders need at least two values")
    if tuple(sorted(n_ladder)) != tuple(n_ladder):
        raise ValueError("n_ladder must be increasing")
    if tuple(sorted(l_ladder)) != tuple(l_ladder):
        raise ValueError("l_ladder must be increasing")

    central_L = 12.0 if 12.0 in l_ladder else l_ladder[len(l_ladder) // 2]
    by_n = [
        cos_put_price(
            chf=chf, cumulants=cumulants, S0=S0, K=K, T=T, r=r, q=q,
            N=n, L=central_L, filter_name=filter_name,
        )
        for n in n_ladder
    ]
    price = float(by_n[-1])
    n_delta = abs(by_n[-1] - by_n[-2])
    by_l = [
        cos_put_price(
            chf=chf, cumulants=cumulants, S0=S0, K=K, T=T, r=r, q=q,
            N=n_ladder[-1], L=L, filter_name=filter_name,
        )
        for L in l_ladder
    ]
    l_delta = max(abs(by_l[-1] - price), abs(by_l[0] - price))
    return price, float(n_delta), float(l_delta)


def dual_oracle_check(
    chf, cumulants, *, S0: float, K: float, T: float, r: float,
    q: float = 0.0, tol: float = 1e-6,
    stability_fraction: float = 1 / 20,
    agreement_fraction: float = 1 / 10,
    cos_n_ladder: tuple[int, ...] = (4096, 8192, 16384),
    cos_l_ladder: tuple[float, ...] = (10.0, 12.0, 14.0),
    fourier_u_ladder: tuple[float, ...] = (50.0, 100.0, 200.0),
    fourier_alpha: float = 0.25,
) -> DualOracleResult:
    """Evaluate both price routes and apply a conservative label gate.

    Defaults require each within-method stability diagnostic to be below
    ``tol / 20`` and COS/Fourier agreement to be below ``tol / 10``.
    These conservative fractions make the reference error small relative to the
    candidate-label tolerance; they should be reported, not silently changed.
    """
    if tol <= 0.0:
        raise ValueError("tol must be positive")
    cos_price, cos_n_delta, cos_l_delta = high_order_cos_price(
        chf, cumulants, S0=S0, K=K, T=T, r=r, q=q,
        n_ladder=cos_n_ladder, l_ladder=cos_l_ladder,
    )
    stability_limit = tol * stability_fraction
    fourier_price, fourier_tail_delta, warning_count, final_u = adaptive_fourier_put_price(
        chf, S0=S0, K=K, T=T, r=r, q=q, u_ladder=fourier_u_ladder,
        alpha=fourier_alpha, tail_target=stability_limit,
    )
    finite = all(math.isfinite(x) for x in (
        cos_price, fourier_price, cos_n_delta, cos_l_delta, fourier_tail_delta,
    ))
    disagreement = abs(cos_price - fourier_price) if finite else float("inf")
    agreement_limit = tol * agreement_fraction
    cos_stable = finite and cos_n_delta <= stability_limit and cos_l_delta <= stability_limit
    fourier_stable = finite and fourier_tail_delta <= stability_limit and warning_count == 0
    agreement_ok = finite and disagreement <= agreement_limit
    return DualOracleResult(
        cos_price=cos_price,
        fourier_price=fourier_price,
        cos_n_delta=cos_n_delta,
        cos_l_delta=cos_l_delta,
        fourier_tail_delta=fourier_tail_delta,
        oracle_disagreement=disagreement,
        cos_stable=cos_stable,
        fourier_stable=fourier_stable,
        agreement_ok=agreement_ok,
        finite=finite,
        integration_warnings=warning_count,
        accepted=cos_stable and fourier_stable and agreement_ok,
        cos_N=cos_n_ladder[-1],
        cos_L=12.0 if 12.0 in cos_l_ladder else cos_l_ladder[len(cos_l_ladder) // 2],
        fourier_u_max=final_u,
        fourier_alpha=fourier_alpha,
    )
