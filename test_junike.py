"""Sanity-check Junike's analytic L and N formulas across all three models."""
from __future__ import annotations

import math

from cos_filters import (
    VGParams, CGMYParams, NIGParams,
    vg_chf, vg_cumulants, cgmy_chf, cgmy_cumulants, nig_chf, nig_cumulants,
    cos_put_price,
)
from junike_bounds import (
    vg_cumulants_n, cgmy_cumulants_n, nig_cumulants_n,
    central_moments_from_cumulants, junike_LN_for_model,
)


def main():
    print("=" * 60)
    print("Closed-form cumulant sanity (centered)")
    print("=" * 60)
    p_vg = VGParams(sigma=0.12, nu=0.2, theta=-0.14); T = 0.1
    c_vg = vg_cumulants_n(T, p_vg, n_max=8)
    c2_analytic_vg = (p_vg.sigma ** 2 + p_vg.nu * p_vg.theta ** 2) * T
    c4_analytic_vg = 3 * (p_vg.sigma ** 4 * p_vg.nu + 2 * p_vg.theta ** 4 * p_vg.nu ** 3
                          + 4 * p_vg.sigma ** 2 * p_vg.theta ** 2 * p_vg.nu ** 2) * T
    print(f"VG: c_2 closed={c_vg[1]:.6e}  expected={c2_analytic_vg:.6e}")
    print(f"VG: c_4 closed={c_vg[3]:.6e}  expected={c4_analytic_vg:.6e}")

    p_nig = NIGParams(alpha=15.0, beta=-5.0, delta=0.5)
    c_nig = nig_cumulants_n(T, p_nig, n_max=8)
    g = math.sqrt(p_nig.alpha ** 2 - p_nig.beta ** 2)
    c2_nig = p_nig.delta * p_nig.alpha ** 2 / g ** 3 * T
    c4_nig = 3 * p_nig.delta * p_nig.alpha ** 2 * (p_nig.alpha ** 2 + 4 * p_nig.beta ** 2) / g ** 7 * T
    print(f"NIG: c_2 closed={c_nig[1]:.6e}  expected={c2_nig:.6e}")
    print(f"NIG: c_4 closed={c_nig[3]:.6e}  expected={c4_nig:.6e}")

    p_cgmy = CGMYParams(C=1.0, G=8.0, M=8.0, Y=0.5)
    c_cgmy = cgmy_cumulants_n(T, p_cgmy, n_max=8)
    from scipy.special import gamma as gfn
    c2_cgmy = T * p_cgmy.C * gfn(2 - p_cgmy.Y) * (p_cgmy.M ** (p_cgmy.Y - 2) + p_cgmy.G ** (p_cgmy.Y - 2))
    c4_cgmy = T * p_cgmy.C * gfn(4 - p_cgmy.Y) * (p_cgmy.M ** (p_cgmy.Y - 4) + p_cgmy.G ** (p_cgmy.Y - 4))
    print(f"CGMY: c_2 closed={c_cgmy[1]:.6e}  expected={c2_cgmy:.6e}")
    print(f"CGMY: c_4 closed={c_cgmy[3]:.6e}  expected={c4_cgmy:.6e}")

    print("\n" + "=" * 60)
    print("Junike L, N at multiple tolerances (S0=100, K=90)")
    print("=" * 60)
    S0, K, r = 100.0, 90.0, 0.10
    for model, params, chf, cum in [
        ("VG", p_vg, vg_chf, vg_cumulants),
        ("CGMY", p_cgmy, cgmy_chf, cgmy_cumulants),
        ("NIG", p_nig, nig_chf, nig_cumulants),
    ]:
        chf_full = lambda u, _c=chf, _p=params: _c(u, T, _p, r=r, q=0.0)
        cum_tuple = cum(T, params, r=r, q=0.0)
        ref = cos_put_price(chf=chf_full, cumulants=cum_tuple,
                            S0=S0, K=K, T=T, r=r, N=8192, L=12.0, filter_name="exp_p6")
        c1c, c2c, c4c = cum_tuple
        fo_scale = math.sqrt(abs(c2c) + math.sqrt(abs(c4c)))
        print(f"\n{model}  (reference price = {ref:.10f})")
        print(f"  {'ε':>10}  {'L_J':>10}  {'L/scale':>10}  {'N_J':>10}  {'err':>12}  {'within ε':>10}")
        for eps in (1e-2, 1e-4, 1e-6, 1e-8):
            L_half, N, mu8, Is = junike_LN_for_model(model, params,
                                                    K=K, T=T, r=r, eps=eps)
            L_param = L_half / fo_scale
            price = cos_put_price(chf=chf_full, cumulants=cum_tuple,
                                  S0=S0, K=K, T=T, r=r, N=N, L=L_param, filter_name="none")
            err = abs(price - ref)
            tag = "PASS" if err < eps else "FAIL"
            print(f"  {eps:10.0e}  {L_half:10.3f}  {L_param:10.3f}  {N:10d}   {err:12.2e}   [{tag}]")


if __name__ == "__main__":
    main()
