"""Reproduce Ruijter, Versteegh & Oosterlee (2015) Sec. 4.2.1.

Figure 3 (VG density) and Table 3 (algebraic indices of convergence) for the
Fang-Oosterlee canonical VG parameters K=90, S0=100, r=0.10, T=0.1,
σ=0.12, θ=−0.14, ν=0.2.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cos_filters import (
    VGParams, vg_chf, vg_cumulants, vg_density_closed_form,
    cos_put_density_filter, FILTER_REGISTRY,
)


def fit_algebraic_index(N_arr: np.ndarray, err_arr: np.ndarray):
    """Fit err ~ C * N^{-p}. Returns p, or NaN if not enough finite points."""
    mask = np.isfinite(err_arr) & (err_arr > 1e-15)
    if mask.sum() < 3:
        return float("nan")
    slope = np.polyfit(np.log(N_arr[mask]), np.log(err_arr[mask]), 1)[0]
    return -slope


def pure_vg_chf(u, T: float, p: VGParams):
    """Pure VG chf (no drift). Matches Madan-Carr-Chang density at x."""
    return (1.0 - 1j * u * p.theta * p.nu + 0.5 * p.sigma ** 2 * u ** 2 * p.nu) ** (-T / p.nu)


def make_figure_3(p: VGParams, T: float, L: float = 10.0, N: int = 256):
    """Reproduce Ruijter Fig. 3: reconstructed VG density vs filters."""
    # Pure VG: c1 = Tθ, c2 = T(σ²+νθ²), c4 = 3T(σ⁴ν + 4σ²θ²ν² + 2θ⁴ν³)
    c1 = T * p.theta
    c2 = T * (p.sigma ** 2 + p.nu * p.theta ** 2)
    c4 = 3 * T * (p.sigma ** 4 * p.nu + 4 * p.sigma ** 2 * p.theta ** 2 * p.nu ** 2 + 2 * p.theta ** 4 * p.nu ** 3)
    chf = lambda u: pure_vg_chf(u, T, p)
    half = L * math.sqrt(abs(c2) + math.sqrt(abs(c4)))
    a, b = c1 - half, c1 + half
    grid = np.linspace(a, b, 801)
    grid_safe = grid[np.abs(grid) > 1e-3]
    rho_true = vg_density_closed_form(grid_safe, T, p)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    selected = ["none", "fejer", "raised_cos", "exp_p2", "exp_p4", "exp_p6"]
    for filt in selected:
        rho = cos_put_density_filter(chf=chf, a=a, b=b, N=N,
                                      filter_name=filt, grid=grid)
        label = FILTER_REGISTRY[filt][0]
        axes[0].plot(grid, rho, label=label, lw=1.0)
    axes[0].plot(grid_safe, rho_true, "k--", label="closed form", lw=1.2)
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("density f(x)")
    axes[0].set_title(f"VG density at T={T}, N={N} (Ruijter Fig. 3)")
    axes[0].set_xlim(c1 - 0.6, c1 + 0.6)
    axes[0].legend(fontsize=9, loc="upper right")
    axes[0].grid(alpha=0.3)

    # Log-error tail panel
    rho_full_grid = vg_density_closed_form(grid, T, p)
    for filt in selected:
        rho = cos_put_density_filter(chf=chf, a=a, b=b, N=N,
                                      filter_name=filt, grid=grid)
        tail = np.abs(rho - rho_full_grid)
        tail[np.abs(grid - c1) < 0.05] = np.nan
        axes[1].semilogy(grid, tail, label=FILTER_REGISTRY[filt][0], lw=1.0)
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("|f_COS(x) - f_true(x)|")
    axes[1].set_title("Pointwise error (log scale)")
    axes[1].set_xlim(c1 - 0.6, c1 + 0.6)
    axes[1].legend(fontsize=9, loc="lower right")
    axes[1].grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig("fig3_vg_density.png", dpi=140)
    plt.close()
    print("Wrote fig3_vg_density.png")


def make_table_3(p: VGParams, L: float = 10.0):
    """Reproduce Ruijter Table 3: algebraic indices over the tail region."""
    Ns = np.array([64, 96, 128, 192, 256, 384, 512, 768, 1024])
    Ts = [0.025, 0.1, 1.0]
    filters = ["none", "fejer", "lanczos", "raised_cos",
               "exp_p2", "exp_p4", "exp_p6", "vandeven_p4", "erfclog_p4"]

    paper_table = {
        "none":       {0.025: 0.25, 0.1: 1, 1.0: 10},
        "fejer":      {0.025: 1, 0.1: 1, 1.0: 1},
        "lanczos":    {0.025: 2, 0.1: 2, 1.0: 2},
        "raised_cos": {0.025: 2, 0.1: 2, 1.0: 2},
        "exp_p2":     {0.025: 2, 0.1: 2, 1.0: 2},
        "exp_p4":     {0.025: 4, 0.1: 4, 1.0: 4},
        "exp_p6":     {0.025: None, 0.1: 6, 1.0: 6},
        "vandeven_p4": {0.025: 4, 0.1: 4, 1.0: 4},
        "erfclog_p4":  {0.025: 4, 0.1: 4, 1.0: 4},
    }

    rows = []
    for filt in filters:
        for T in Ts:
            c1 = T * p.theta
            c2 = T * (p.sigma ** 2 + p.nu * p.theta ** 2)
            c4 = 3 * T * (p.sigma ** 4 * p.nu + 4 * p.sigma ** 2 * p.theta ** 2 * p.nu ** 2
                          + 2 * p.theta ** 4 * p.nu ** 3)
            chf = lambda u, _T=T: pure_vg_chf(u, _T, p)
            half = L * math.sqrt(abs(c2) + math.sqrt(abs(c4)))
            a, b = c1 - half, c1 + half
            tail_mask_grid = np.linspace(a, b, 401)
            outer = np.abs(tail_mask_grid - c1) > 0.1 * (b - a)
            errs = []
            for N in Ns:
                rho = cos_put_density_filter(chf=chf, a=a, b=b, N=N,
                                              filter_name=filt, grid=tail_mask_grid)
                rho_true = vg_density_closed_form(tail_mask_grid, T, p)
                err = np.nanmax(np.abs(rho[outer] - rho_true[outer]))
                errs.append(err)
            errs_arr = np.array(errs)
            # Trim to the decreasing regime (cut at first plateau or below 1e-12)
            valid = errs_arr > 1e-12
            for i in range(1, len(errs_arr)):
                if errs_arr[i] > errs_arr[i-1] * 0.95:
                    valid[i:] = False
                    break
            p_fit = fit_algebraic_index(Ns[valid], errs_arr[valid]) if valid.sum() >= 3 else float("nan")
            paper_val = paper_table.get(filt, {}).get(T, None)
            rows.append({
                "filter": FILTER_REGISTRY[filt][0],
                "T": T,
                "algebraic_index_mine": round(p_fit, 2) if not math.isnan(p_fit) else None,
                "algebraic_index_paper": paper_val,
            })

    df = pd.DataFrame(rows)
    pivot = df.pivot(index="filter", columns="T",
                     values=["algebraic_index_mine", "algebraic_index_paper"])
    df.to_csv("table3_algebraic_index.csv", index=False)
    print("Wrote table3_algebraic_index.csv")
    print("\nTable 3 reproduction (mine vs paper):")
    print(pivot.to_string())
    return pivot


def main():
    p = VGParams(sigma=0.12, nu=0.2, theta=-0.14)
    make_figure_3(p, T=0.1)
    make_table_3(p)


if __name__ == "__main__":
    main()
