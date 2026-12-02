"""Junike (2024) Thm 1 analytic L and N formulas for the COS method.

Reproduces equations (4)-(6) of Brignone, Stier & Junike (2025), which cite
Junike (2024, Numerische Mathematik):

    L(ε, μ_n) = μ_n * (2 K e^{-rT} / ε)^{1/n}                    (4)
    N(ε, I_s) = I_s * (2^{s+5/2} * L^{s+2} * 12 K e^{-rT}
                       / (s π^{s+1} ε))^{1/s}                    (5)
    I_s       = (1/(2π) ∫_ℝ |u|^{s+1} |φ_X(u)| du)^{1/s}         (6)

where μ_n is the n-th root of the n-th central moment of the centered
log-return X. Defaults: n = 8, s = 19 (Brignone et al. 2025, Sec. 2.2).
"""
from __future__ import annotations

import math
from math import comb, factorial, gamma as gamma_fn

import numpy as np
from scipy.integrate import quad

from cos_filters import VGParams, CGMYParams, NIGParams


# ----------------------------------------------------------------------
# Analytic cumulants of the centered log-return (per model)
# ----------------------------------------------------------------------

def vg_cumulants_n(T: float, p: VGParams, n_max: int = 8):
    """Cumulants c_1..c_{n_max} of centered VG (c_1 = 0).

    Derivation: ψ_centered(u) = -(T/ν) log(1 - iuθν + 0.5σ²u²ν) - iuTθ.
    Expanding the log gives, for n ≥ 1,
        c_n = n! T Σ_{j=0}^{⌊n/2⌋} (1/(n-j)) C(n-j, j)
              · θ^(n-2j) (σ²/2)^j ν^(n-j-1)
    minus the linear-drift correction at n = 1.
    """
    sigma, nu, theta = p.sigma, p.nu, p.theta
    out = []
    for n in range(1, n_max + 1):
        total = 0.0
        for j in range(0, n // 2 + 1):
            k = n - j
            if k < 1:
                continue
            total += (1.0 / k) * comb(k, j) * theta ** (n - 2 * j) * (0.5 * sigma * sigma) ** j * nu ** (n - j - 1)
        c_n = factorial(n) * T * total
        if n == 1:
            c_n = 0.0  # centered
        out.append(c_n)
    return out


def cgmy_cumulants_n(T: float, p: CGMYParams, n_max: int = 8):
    """Cumulants c_1..c_{n_max} of centered CGMY (c_1 = 0).

    From ψ_centered(u) = T C Γ(-Y) ((M-iu)^Y - M^Y + (G+iu)^Y - G^Y)
        - (linear drift such that c_1 = 0).
    For n ≥ 2: c_n = T C Γ(n - Y) (M^{Y-n} + (-1)^n G^{Y-n}).
    """
    C, G, M, Y = p.C, p.G, p.M, p.Y
    out = [0.0]  # c_1
    for n in range(2, n_max + 1):
        c_n = T * C * gamma_fn(n - Y) * (M ** (Y - n) + (-1) ** n * G ** (Y - n))
        out.append(c_n)
    return out


def nig_cumulants_n(T: float, p: NIGParams, n_max: int = 8):
    """Cumulants c_1..c_{n_max} of centered NIG (c_1 = 0).

    h(t) := sqrt(α² - (β+t)²) so h(0) = γ. Then κ_n = -δ h^(n)(0) for n ≥ 1,
    and c_n = T κ_n. Expanding h/γ in powers of t:
        [t^n] h/γ = Σ_{k=⌈n/2⌉}^{n} C(1/2, k) (-1)^k
                    · C(k, n-k) · (2β/γ²)^{2k-n} · (1/γ²)^{n-k}
    so h^(n)(0) = n! γ · ([t^n] h/γ).
    """
    a, b, d = p.alpha, p.beta, p.delta
    g2 = a * a - b * b
    if g2 <= 0:
        raise ValueError("NIG requires α² > β²")
    g = math.sqrt(g2)

    def binom_half(k: int) -> float:
        # C(1/2, k)
        if k == 0:
            return 1.0
        prod = 1.0
        for i in range(k):
            prod *= (0.5 - i)
        return prod / factorial(k)

    out = [0.0]  # c_1
    for n in range(2, n_max + 1):
        s = 0.0
        for k in range((n + 1) // 2, n + 1):
            s += (
                binom_half(k) * (-1) ** k *
                comb(k, n - k) *
                (2.0 * b / g2) ** (2 * k - n) *
                (1.0 / g2) ** (n - k)
            )
        h_n = factorial(n) * g * s
        kappa_n = -d * h_n
        out.append(T * kappa_n)
    return out


# ----------------------------------------------------------------------
# Central moments from cumulants (X centered: c_1 = 0)
# ----------------------------------------------------------------------

def central_moments_from_cumulants(cumulants):
    """μ_2..μ_{n_max} of centered X."""
    c = [0.0] + list(cumulants)
    while len(c) < 9:
        c.append(0.0)
    mu = [None, None]
    mu.append(c[2])                                                              # μ_2
    mu.append(c[3])                                                              # μ_3
    mu.append(c[4] + 3 * c[2] ** 2)                                              # μ_4
    mu.append(c[5] + 10 * c[3] * c[2])                                           # μ_5
    mu.append(c[6] + 15 * c[4] * c[2] + 10 * c[3] ** 2 + 15 * c[2] ** 3)         # μ_6
    mu.append(c[7] + 21 * c[5] * c[2] + 35 * c[4] * c[3] + 105 * c[3] * c[2] ** 2)  # μ_7
    mu.append(
        c[8]
        + 28 * c[6] * c[2] + 56 * c[5] * c[3] + 35 * c[4] ** 2
        + 210 * c[4] * c[2] ** 2 + 280 * c[3] ** 2 * c[2]
        + 105 * c[2] ** 4
    )                                                                            # μ_8
    return mu


# ----------------------------------------------------------------------
# Junike eq. (4), (5), (6)
# ----------------------------------------------------------------------

def junike_L(K: float, T: float, r: float, eps: float,
             central_moments, n: int = 8) -> float:
    mu_n = abs(central_moments[n]) ** (1.0 / n)
    return mu_n * (2.0 * K * math.exp(-r * T) / eps) ** (1.0 / n)


def junike_I_s(chf_centered, s: int = 19, u_max: float = 5e2) -> float:
    integrand = lambda u: abs(u) ** (s + 1) * abs(chf_centered(u))
    val, _ = quad(integrand, 0.0, u_max, limit=400)
    val *= 2.0 / (2.0 * math.pi)  # |u|^{s+1} even ⇒ ∫_ℝ = 2 ∫_0^∞
    return val ** (1.0 / s)


def junike_N(K: float, T: float, r: float, eps: float, L: float,
             I_s: float, s: int = 19) -> int:
    factor = (
        2.0 ** (s + 2.5) * L ** (s + 2) * 12.0 * K * math.exp(-r * T)
        / (s * math.pi ** (s + 1) * eps)
    )
    return int(math.ceil(I_s * factor ** (1.0 / s)))


# ----------------------------------------------------------------------
# High-level convenience
# ----------------------------------------------------------------------

def junike_LN_for_model(model: str, params, *,
                        K: float, T: float, r: float, eps: float,
                        n: int = 8, s: int = 19):
    """Return (L, N, μ_n, I_s) for one of {'VG', 'CGMY', 'NIG'}."""
    from cos_filters import vg_chf, cgmy_chf, nig_chf, vg_cumulants, cgmy_cumulants, nig_cumulants

    if model == "VG":
        cums = vg_cumulants_n(T, params, n_max=max(n, 8))
        c1_full = vg_cumulants(T, params, r=r, q=0.0)[0]
        chf_centered = lambda u: vg_chf(u, T, params, r=r, q=0.0) * np.exp(-1j * u * c1_full)
    elif model == "CGMY":
        cums = cgmy_cumulants_n(T, params, n_max=max(n, 8))
        c1_full = cgmy_cumulants(T, params, r=r, q=0.0)[0]
        chf_centered = lambda u: cgmy_chf(u, T, params, r=r, q=0.0) * np.exp(-1j * u * c1_full)
    elif model == "NIG":
        cums = nig_cumulants_n(T, params, n_max=max(n, 8))
        c1_full = nig_cumulants(T, params, r=r, q=0.0)[0]
        chf_centered = lambda u: nig_chf(u, T, params, r=r, q=0.0) * np.exp(-1j * u * c1_full)
    else:
        raise ValueError(model)

    mu = central_moments_from_cumulants(cums)
    L = junike_L(K, T, r, eps, mu, n=n)
    I_s = junike_I_s(chf_centered, s=s)
    N = junike_N(K, T, r, eps, L, I_s, s=s)
    return L, N, mu[n], I_s
