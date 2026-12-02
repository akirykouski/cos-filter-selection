"""Check the closed-form put cosine coefficients against numerical quadrature.

Covers the three positions of the truncation interval [a, b] relative to the
kink of the put payoff at x = 0: a < 0 < b (the usual case), b < 0 (whole
interval in the exercise region) and a >= 0 (payoff zero on the interval).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from cos_filters import _put_cosine_coeffs


def g_quad(K, a, b, k):
    w = b - a
    f = lambda x: K * max(1.0 - np.exp(x), 0.0) * np.cos(k * np.pi * (x - a) / w)
    pts = [0.0] if a < 0.0 < b else None
    return 2.0 / w * quad(f, a, b, points=pts, limit=400, epsabs=1e-13)[0]


def main():
    K, N = 100.0, 12
    for a, b in [(-1.3, 0.9), (-2.0, -0.4), (-0.7, -0.05), (0.1, 1.5)]:
        g = _put_cosine_coeffs(K, a, b, N)
        ref = np.array([g_quad(K, a, b, k) for k in range(N + 1)])
        err = float(np.max(np.abs(g - ref)))
        print(f"[a, b] = [{a}, {b}]: max |g_k - quad| = {err:.2e}")
        assert err < 1e-8, (a, b, err)
    print("PASS")


if __name__ == "__main__":
    main()
