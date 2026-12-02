"""Sanity checks for the COS+filter module.

1. VG density reconstruction: COS approximation should match closed-form.
2. Black-Scholes-like check: high-N COS price should be tight under all 3 models.
3. Filter convergence: exp p=6 should beat 'none' on VG at short T.
"""
from __future__ import annotations

import math
import numpy as np

from cos_filters import (
    VGParams, CGMYParams, NIGParams,
    vg_chf, vg_cumulants, vg_density_closed_form,
    cgmy_chf, cgmy_cumulants,
    nig_chf, nig_cumulants,
    cos_put_price, cos_put_density_filter,
)


def main():
    print("=" * 60)
    print("Sanity checks for cos_filters.py")
    print("=" * 60)

    # ---- VG density reconstruction (Ruijter Sec. 4.2.1 setup) ----
    p_vg = VGParams(sigma=0.12, nu=0.2, theta=-0.14)
    T = 0.1
    chf_centered = lambda u: vg_chf(u, T, p_vg, r=0.0, q=0.0) * np.exp(
        -1j * u * vg_cumulants(T, p_vg, r=0.0, q=0.0)[0]
    )
    c1, c2, c4 = vg_cumulants(T, p_vg, r=0.0, q=0.0)
    L = 10.0
    half = L * math.sqrt(abs(c2) + math.sqrt(abs(c4)))
    a, b = -half, half  # density of centered x has zero c1 by construction

    grid = np.linspace(a, b, 401)
    rho_true = vg_density_closed_form(grid, T, p_vg)

    for filt in ("none", "exp_p6"):
        rho_cos = cos_put_density_filter(
            chf=chf_centered, a=a, b=b, N=256, filter_name=filt, grid=grid
        )
        sup_err = float(np.max(np.abs(rho_cos - rho_true)))
        # Tail error in Ruijter is sup over |y - c1| > 0.1*(b-a)
        tail_mask = np.abs(grid) > 0.1 * (b - a)
        tail_err = float(np.max(np.abs(rho_cos[tail_mask] - rho_true[tail_mask])))
        print(f"  VG density [{filt:>8}]: sup-error={sup_err:.3e}  tail-error={tail_err:.3e}")

    # ---- Put price tightness across models (use very high N as reference) ----
    print("\nPut price (S0=100, K=90, r=0.10, T=0.1):")
    refs = {}
    for label, build in [
        ("VG",   lambda: (vg_chf,  vg_cumulants,  VGParams(0.12, 0.2, -0.14))),
        ("CGMY", lambda: (cgmy_chf, cgmy_cumulants, CGMYParams(C=1.0, G=8.0, M=8.0, Y=0.5))),
        ("NIG",  lambda: (nig_chf, nig_cumulants, NIGParams(alpha=15.0, beta=-5.0, delta=0.5))),
    ]:
        chf_fn, cum_fn, params = build()
        chf = lambda u, _f=chf_fn, _p=params: _f(u, T, _p, r=0.10, q=0.0)
        cum = cum_fn(T, params, r=0.10, q=0.0)
        ref = cos_put_price(chf=chf, cumulants=cum, S0=100, K=90, T=T, r=0.10,
                            N=4096, L=12.0, filter_name="exp_p6")
        refs[label] = ref
        print(f"  {label:5}: ref price = {ref:.10f}")

    # ---- Filter convergence on VG at short T ----
    print("\nVG filter convergence (T=0.1, K=90, S0=100), price - ref:")
    chf_fn = lambda u, _p=VGParams(0.12, 0.2, -0.14): vg_chf(u, T, _p, r=0.10)
    cum = vg_cumulants(T, VGParams(0.12, 0.2, -0.14), r=0.10)
    ref_vg = refs["VG"]
    for N in (32, 64, 128, 256):
        line = f"  N={N:4d}: "
        for filt in ("none", "fejer", "raised_cos", "exp_p6"):
            price = cos_put_price(
                chf=chf_fn, cumulants=cum, S0=100, K=90, T=T, r=0.10,
                N=N, L=10.0, filter_name=filt,
            )
            line += f"{filt}={abs(price - ref_vg):.2e}  "
        print(line)


if __name__ == "__main__":
    main()
