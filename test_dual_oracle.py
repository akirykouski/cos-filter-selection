"""Assertion-based validation for the independent Fourier reference pricer."""
from __future__ import annotations

import math
import numpy as np

from dual_oracle import adaptive_fourier_put_price, dual_oracle_check


def bs_put(S0: float, K: float, T: float, r: float, sigma: float) -> float:
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    normal = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    return K * math.exp(-r * T) * normal(-d2) - S0 * normal(-d1)


def main() -> None:
    S0, K, T, r, sigma = 100.0, 105.0, 0.75, 0.03, 0.25
    chf = lambda u: np.exp(1j * u * (r - 0.5 * sigma**2) * T - 0.5 * sigma**2 * T * u**2)
    exact = bs_put(S0, K, T, r, sigma)
    price, tail_delta, warning_count, final_u = adaptive_fourier_put_price(
        chf, S0=S0, K=K, T=T, r=r,
    )
    error = abs(price - exact)
    assert warning_count == 0, f"unexpected integration warnings: {warning_count}"
    assert tail_delta < 1e-9, f"Fourier bound did not converge: {tail_delta:.3e}"
    assert error < 1e-8, f"Fourier price disagrees with Black--Scholes: {error:.3e}"
    print(
        f"Black--Scholes test: price error={error:.3e}, "
        f"tail delta={tail_delta:.3e}, final u={final_u:.0f}"
    )


if __name__ == "__main__":
    main()
