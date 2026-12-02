"""COS method with spectral filters for non-smooth Lévy models.

Models: VG, CGMY, NIG.
Filters: none, Fejér, Lanczos, raised cosine, exponential (p=2/4/6),
         Vandeven (p=4), Erfc-Log (p=4).
References:
  Fang & Oosterlee (2009) — original COS method (SIAM J. Sci. Comput. 31(2), 826-848;
    published online 2008, in the 2009 volume).
  Ruijter, Versteegh & Oosterlee (2015) — spectral filters in COS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import betainc, erfc, gamma as gamma_fn


# ------------------------------------------------------------------
# Characteristic functions and cumulants for non-smooth Lévy models
# ------------------------------------------------------------------

@dataclass
class VGParams:
    sigma: float
    nu: float
    theta: float


@dataclass
class CGMYParams:
    C: float
    G: float
    M: float
    Y: float


@dataclass
class NIGParams:
    alpha: float
    beta: float
    delta: float


def vg_chf(u, T, p: VGParams, r: float, q: float = 0.0):
    """Risk-neutral characteristic function of log(S_T / S_0) for VG."""
    sigma, nu, theta = p.sigma, p.nu, p.theta
    omega = math.log(1.0 - theta * nu - 0.5 * sigma * sigma * nu) / nu
    drift = (r - q + omega) * T
    return np.exp(1j * u * drift) * (
        1.0 - 1j * u * theta * nu + 0.5 * sigma * sigma * u * u * nu
    ) ** (-T / nu)


def vg_cumulants(T, p: VGParams, r: float, q: float = 0.0):
    """Cumulants c1, c2, c4 of log(S_T / S_0) for VG (Fang-Oosterlee 2009)."""
    sigma, nu, theta = p.sigma, p.nu, p.theta
    omega = math.log(1.0 - theta * nu - 0.5 * sigma * sigma * nu) / nu
    c1 = (r - q + omega + theta) * T
    c2 = (sigma * sigma + nu * theta * theta) * T
    c4 = 3.0 * (
        sigma ** 4 * nu
        + 2.0 * theta ** 4 * nu ** 3
        + 4.0 * sigma * sigma * theta * theta * nu * nu
    ) * T
    return c1, c2, c4


def cgmy_chf(u, T, p: CGMYParams, r: float, q: float = 0.0):
    """Risk-neutral characteristic function of log(S_T / S_0) for CGMY."""
    C, G, M, Y = p.C, p.G, p.M, p.Y
    gY = gamma_fn(-Y)
    omega = -C * gY * ((M - 1.0) ** Y - M ** Y + (G + 1.0) ** Y - G ** Y)
    drift = (r - q + omega) * T
    psi = C * gY * ((M - 1j * u) ** Y - M ** Y + (G + 1j * u) ** Y - G ** Y)
    return np.exp(1j * u * drift + T * psi)


def cgmy_cumulants(T, p: CGMYParams, r: float, q: float = 0.0):
    """Cumulants c1, c2, c4 of log(S_T / S_0) for CGMY."""
    C, G, M, Y = p.C, p.G, p.M, p.Y
    gY = gamma_fn(-Y)
    omega = -C * gY * ((M - 1.0) ** Y - M ** Y + (G + 1.0) ** Y - G ** Y)
    c1 = (r - q + omega) * T + C * T * gamma_fn(1.0 - Y) * (M ** (Y - 1) - G ** (Y - 1))
    c2 = C * T * gamma_fn(2.0 - Y) * (M ** (Y - 2) + G ** (Y - 2))
    c4 = C * T * gamma_fn(4.0 - Y) * (M ** (Y - 4) + G ** (Y - 4))
    return c1, c2, c4


def nig_chf(u, T, p: NIGParams, r: float, q: float = 0.0):
    """Risk-neutral characteristic function of log(S_T / S_0) for NIG."""
    a, b, d = p.alpha, p.beta, p.delta
    omega = d * (math.sqrt(a * a - (b + 1.0) ** 2) - math.sqrt(a * a - b * b))
    drift = (r - q + omega) * T
    psi = d * (
        np.sqrt(a * a - b * b) - np.sqrt(a * a - (b + 1j * u) ** 2)
    )
    return np.exp(1j * u * drift + T * psi)


def nig_cumulants(T, p: NIGParams, r: float, q: float = 0.0):
    """Cumulants c1, c2, c4 of log(S_T / S_0) for NIG."""
    a, b, d = p.alpha, p.beta, p.delta
    g = math.sqrt(a * a - b * b)
    omega = d * (math.sqrt(a * a - (b + 1.0) ** 2) - g)
    c1 = (r - q + omega) * T + d * T * b / g
    c2 = d * T * a * a / g ** 3
    c4 = 3.0 * d * T * a * a * (a * a + 4.0 * b * b) / g ** 7
    return c1, c2, c4


# ------------------------------------------------------------------
# Spectral filters (Ruijter et al. 2015, Sec. 3.2.1)
# ------------------------------------------------------------------

def filter_fejer(eta: np.ndarray) -> np.ndarray:
    return 1.0 - np.abs(eta)


def filter_lanczos(eta: np.ndarray) -> np.ndarray:
    out = np.ones_like(eta)
    nz = eta != 0
    out[nz] = np.sin(np.pi * eta[nz]) / (np.pi * eta[nz])
    return out


def filter_raised_cosine(eta: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.cos(np.pi * eta))


def filter_exponential(eta: np.ndarray, p: int) -> np.ndarray:
    """Gottlieb-Shu exponential filter; α = -log ε_machine ≈ 36.04 for double."""
    alpha = -math.log(np.finfo(float).eps)
    return np.exp(-alpha * np.abs(eta) ** p)


def filter_vandeven(eta: np.ndarray, p: int) -> np.ndarray:
    """ŝ(η) = 1 - I_|η|(p, p) where I is the regularized incomplete beta."""
    return 1.0 - betainc(p, p, np.clip(np.abs(eta), 0.0, 1.0))


def filter_erfclog(eta: np.ndarray, p: int) -> np.ndarray:
    """Erfc-Log filter (Boyd 1996); analytic approx of Vandeven."""
    a = np.abs(eta)
    out = np.empty_like(a)
    # Endpoints: ŝ(0)=1, ŝ(1)=0.
    out[a <= 0.0] = 1.0
    out[a >= 1.0] = 0.0
    interior = (a > 0.0) & (a < 1.0)
    if np.any(interior):
        ai = a[interior]
        denom = 4.0 * (ai - 0.5) ** 2
        # near η = 1/2 we have 0/0; the limit is 1 inside the sqrt.
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(denom > 1e-14,
                             -np.log(np.maximum(1.0 - denom, 1e-300)) / np.where(denom > 1e-14, denom, 1.0),
                             1.0)
        out[interior] = 0.5 * erfc(2.0 * math.sqrt(p) * (ai - 0.5) * np.sqrt(ratio))
    return out


FILTER_REGISTRY = {
    "none":        ("No filter",        lambda eta: np.ones_like(eta), 0),
    "fejer":       ("Fejér",            filter_fejer,                   1),
    "lanczos":     ("Lanczos",          filter_lanczos,                 1),
    "raised_cos":  ("Raised cosine",    filter_raised_cosine,           2),
    "exp_p2":      ("Exponential p=2",  lambda eta: filter_exponential(eta, 2), 2),
    "exp_p4":      ("Exponential p=4",  lambda eta: filter_exponential(eta, 4), 4),
    "exp_p6":      ("Exponential p=6",  lambda eta: filter_exponential(eta, 6), 6),
    "vandeven_p4": ("Vandeven p=4",     lambda eta: filter_vandeven(eta, 4), 4),
    "erfclog_p4":  ("Erfc-Log p=4",     lambda eta: filter_erfclog(eta, 4), 4),
}


def apply_filter(name: str, k: np.ndarray, N: int) -> np.ndarray:
    eta = k / N
    return FILTER_REGISTRY[name][1](eta)


# ------------------------------------------------------------------
# COS pricer for European put (with optional spectral filter)
# ------------------------------------------------------------------

def _put_cosine_coeffs(K: float, a: float, b: float, N: int) -> np.ndarray:
    """Closed-form g_k for European put: payoff K*max(1-e^x, 0), x = log(S/K).
    Nonzero on x ∈ [a, min(0, b)] if a < 0; zero on [0, b] when b > 0."""
    k = np.arange(N + 1)
    if a >= 0.0:
        return np.zeros(N + 1)
    d = min(0.0, b)
    c = a
    width = b - a
    omega = k * np.pi / width

    # χ_k = ∫_c^d e^x cos(kπ(x-a)/(b-a)) dx
    cos_d = np.cos(omega * (d - a))
    cos_c = np.cos(omega * (c - a))
    sin_d = np.sin(omega * (d - a))
    sin_c = np.sin(omega * (c - a))
    chi = (
        cos_d * math.exp(d)
        - cos_c * math.exp(c)
        + omega * sin_d * math.exp(d)
        - omega * sin_c * math.exp(c)
    ) / (1.0 + omega ** 2)

    # ψ_k = ∫_c^d cos(kπ(x-a)/(b-a)) dx
    psi = np.empty_like(k, dtype=float)
    psi[0] = d - c
    nz = k > 0
    psi[nz] = (sin_d[nz] - sin_c[nz]) * width / (k[nz] * np.pi)

    return 2.0 * K / width * (-chi + psi)


def cos_put_price(
    *,
    chf,
    cumulants,
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    N: int = 256,
    L: float = 10.0,
    filter_name: str = "none",
):
    """Price a European put with the (filter-)COS method.

    `chf(u)` must return the characteristic function of x = log(S_T / S_0);
    `cumulants` is a (c1, c2, c4) tuple for that same x.
    """
    c1, c2, c4 = cumulants
    half = L * math.sqrt(abs(c2) + math.sqrt(abs(c4)))
    a, b = c1 - half, c1 + half

    # We work in y = log(S_T / K), so shift by x0 = log(S0/K)
    x0 = math.log(S0 / K)
    a_y = a + x0
    b_y = b + x0
    width = b_y - a_y

    g = _put_cosine_coeffs(K, a_y, b_y, N)

    k = np.arange(N + 1)
    u = k * np.pi / width
    phi = chf(u)
    weights = apply_filter(filter_name, k, N) if filter_name != "none" else 1.0
    factor = np.exp(1j * u * (x0 - a_y))  # arg of cosine series at y = x0
    summand = (phi * factor).real * g * weights
    summand[0] *= 0.5  # Σ' notation
    return math.exp(-r * T) * summand.sum()


def cos_put_density_filter(
    *,
    chf,
    a: float,
    b: float,
    N: int,
    filter_name: str,
    grid: np.ndarray,
):
    """Reconstruct the density of x on [a,b] from chf using the (filter-)COS series."""
    width = b - a
    k = np.arange(N + 1)
    u = k * np.pi / width
    phi = chf(u)
    P = (2.0 / width) * (phi * np.exp(-1j * u * a)).real
    weights = apply_filter(filter_name, k, N)
    P_filt = P * weights
    P_filt[0] *= 0.5

    # Series: Σ' P_k cos(kπ(y-a)/(b-a))
    cos_basis = np.cos(np.outer(grid - a, u))  # (M, N+1)
    return cos_basis @ P_filt


def vg_density_closed_form(x, T, p: VGParams):
    """Madan-Carr-Chang (1998) closed-form VG density at x (centered, no drift)."""
    from scipy.special import kv

    sigma, nu, theta = p.sigma, p.nu, p.theta
    coef = (
        2.0 * np.exp(theta * x / sigma ** 2) /
        (nu ** (T / nu) * math.sqrt(2.0 * math.pi) * sigma * gamma_fn(T / nu))
    )
    arg = np.abs(x) * math.sqrt(2.0 * sigma ** 2 / nu + theta ** 2) / sigma ** 2
    base = (np.abs(x) ** 2 / (2.0 * sigma ** 2 / nu + theta ** 2)) ** (T / (2.0 * nu) - 0.25)
    bessel = kv(T / nu - 0.5, arg)
    return coef * base * bessel
