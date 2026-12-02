"""Multi-model dataset for the spectral-filter + ML COS selector.

For each sample (model, parameters, option spec):
  - Compute a high-N reference put price.
  - For every (filter, L) combination on a small grid, find the smallest
    N in {24, 32, 48, 64, ..., 1536} such that |price - reference| < TOL.
  - Record the global best (filter, L, N) and the by-filter table.

Models: VG, CGMY, NIG. Parameter ranges chosen so the densities are
non-smooth enough that filter choice actually matters, while staying
finite (no exploding cumulants).
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy.stats import qmc

from cos_filters import (
    VGParams, CGMYParams, NIGParams,
    vg_chf, vg_cumulants,
    cgmy_chf, cgmy_cumulants,
    nig_chf, nig_cumulants,
    cos_put_price, FILTER_REGISTRY,
)


class QMCRng:
    """Quasi-Monte-Carlo wrapper that mimics np.random.Generator.uniform / choice.

    Pre-generates a Sobol sequence in [0, 1)^dim and serves dimensions on demand.
    Each `.uniform(a, b)` consumes one dimension; each `.choice(...)` consumes
    one dimension and maps the uniform to the selected option.

    For QMC honesty we use one Sobol point per (instance, family) tuple, where
    each Sobol point covers all parameter dimensions needed for that family.
    The wrapper falls back to PRNG once the pre-generated Sobol points are
    exhausted (we generate plenty up-front).
    """

    def __init__(self, n_points: int, dim: int, seed: int):
        # Sobol sample in [0, 1)^dim. seed gives reproducibility.
        sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
        # round n_points up to next power of 2 (Sobol's natural sample size)
        m = max(1, int(math.ceil(math.log2(max(2, n_points)))))
        self._points = sampler.random_base2(m=m)
        self._n = self._points.shape[0]
        self._row = 0
        self._col = 0
        self._dim = dim
        self._fallback = np.random.default_rng(seed)

    def _next_unit(self) -> float:
        if self._row >= self._n:
            return float(self._fallback.uniform(0.0, 1.0))
        v = self._points[self._row, self._col]
        self._col += 1
        if self._col >= self._dim:
            self._col = 0
            self._row += 1
        return float(v)

    def uniform(self, a: float, b: float) -> float:
        return float(a + (b - a) * self._next_unit())

    def choice(self, options):
        u = self._next_unit()
        idx = min(len(options) - 1, int(u * len(options)))
        return options[idx]

# ----------------------------------------------------------------------
# Grid of (filter, L, N) candidates.
# ----------------------------------------------------------------------
FILTERS = list(FILTER_REGISTRY.keys())
N_GRID = [24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536]
L_FIXED = 10.0  # follow Ruijter et al. 2015 default; ML predicts (filter, N).
REF_N = 4096
REF_L = 12.0
REF_FILTER = "exp_p6"
TOL = 1e-6
TOL_GRID = [1e-4, 1e-6, 1e-8, 1e-10]  # exposed via per-tol columns for task #4


# ----------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------

def sample_vg(rng: np.random.Generator, hard: bool = False):
    if hard:
        sigma = float(rng.uniform(0.08, 0.20))
        nu    = float(rng.uniform(0.05, 0.20))  # smaller ν = slower chf decay
        theta = float(rng.uniform(-0.30, 0.10))
    else:
        sigma = float(rng.uniform(0.08, 0.30))
        nu    = float(rng.uniform(0.05, 0.50))
        theta = float(rng.uniform(-0.30, 0.10))
    while 1.0 - theta * nu - 0.5 * sigma ** 2 * nu <= 1e-3:
        nu = float(rng.uniform(0.05, 0.20 if hard else 0.50))
        theta = float(rng.uniform(-0.30, 0.10))
    return VGParams(sigma=sigma, nu=nu, theta=theta)


def sample_cgmy(rng: np.random.Generator, hard: bool = False):
    if hard:
        Y = float(rng.uniform(0.1, 0.6))  # small Y = slow polynomial chf decay
    else:
        Y = float(rng.choice([rng.uniform(0.1, 0.9), rng.uniform(1.1, 1.7)]))
    C = float(rng.uniform(0.05, 1.5))
    G = float(rng.uniform(2.0, 15.0))
    M = float(rng.uniform(2.0, 15.0))
    return CGMYParams(C=C, G=G, M=M, Y=Y)


def sample_nig(rng: np.random.Generator, hard: bool = False):
    if hard:
        alpha = float(rng.uniform(5.0, 15.0))
        beta  = float(rng.uniform(-7.0, 3.0))
        delta = float(rng.uniform(0.05, 0.30))  # small δ = thinner peak, harder
    else:
        alpha = float(rng.uniform(5.0, 25.0))
        beta  = float(rng.uniform(-10.0, 5.0))
        delta = float(rng.uniform(0.1, 1.2))
    while abs(beta) >= alpha - 1.5:
        beta = float(rng.uniform(-7.0 if hard else -10.0, 3.0 if hard else 5.0))
    return NIGParams(alpha=alpha, beta=beta, delta=delta)


def sample_option(rng: np.random.Generator, hard: bool = False):
    if hard:
        T = float(rng.uniform(0.02, 0.30))  # short maturity = Gibbs regime
        moneyness = float(rng.uniform(0.7, 1.3))
    else:
        T = float(rng.uniform(0.05, 1.5))
        moneyness = float(rng.uniform(0.7, 1.3))
    K = 100.0 * moneyness
    r = float(rng.uniform(0.0, 0.10))
    return dict(S0=100.0, K=K, T=T, r=r, q=0.0, moneyness=moneyness)


# ----------------------------------------------------------------------
# Pricing helpers
# ----------------------------------------------------------------------

def make_chf_cum(model_name: str, params, T, r, q):
    if model_name == "VG":
        return (lambda u: vg_chf(u, T, params, r, q),
                vg_cumulants(T, params, r, q))
    if model_name == "CGMY":
        return (lambda u: cgmy_chf(u, T, params, r, q),
                cgmy_cumulants(T, params, r, q))
    if model_name == "NIG":
        return (lambda u: nig_chf(u, T, params, r, q),
                nig_cumulants(T, params, r, q))
    raise ValueError(model_name)


def reference_price(model_name, params, opt):
    chf, cum = make_chf_cum(model_name, params, opt["T"], opt["r"], opt["q"])
    return cos_put_price(
        chf=chf, cumulants=cum, S0=opt["S0"], K=opt["K"], T=opt["T"], r=opt["r"],
        N=REF_N, L=REF_L, filter_name=REF_FILTER,
    )


def smallest_N_to_tol(chf_fn, cum, opt, filt: str, L: float, ref: float, tol: float):
    """Return smallest N in N_GRID s.t. |price - ref| < tol; -1 if none."""
    for N in N_GRID:
        try:
            price = cos_put_price(
                chf=chf_fn, cumulants=cum,
                S0=opt["S0"], K=opt["K"], T=opt["T"], r=opt["r"],
                N=N, L=L, filter_name=filt,
            )
        except Exception:
            continue
        if math.isfinite(price) and abs(price - ref) < tol:
            return N, price
    return -1, float("nan")


# ----------------------------------------------------------------------
# Sample-level feature engineering
# ----------------------------------------------------------------------

def model_features(model_name: str, params, T: float):
    """Generic features used across models. We expose:
      • Two 'decay-exponent' proxies: how fast |φ(u)| → 0.
      • Standardized model parameters.
    """
    feats = {"model": model_name}
    if model_name == "VG":
        feats.update({"vg_sigma": params.sigma, "vg_nu": params.nu, "vg_theta": params.theta,
                      "decay_exponent": 2.0 * T / params.nu,        # |φ| ~ |u|^(-2T/ν)
                      "decay_exponent2": 2.0 * T / params.nu})
    elif model_name == "CGMY":
        feats.update({"cgmy_C": params.C, "cgmy_G": params.G, "cgmy_M": params.M, "cgmy_Y": params.Y,
                      "decay_exponent": params.Y,                    # exp tail: exp(−c|u|^Y)
                      "decay_exponent2": params.Y})
    elif model_name == "NIG":
        feats.update({"nig_alpha": params.alpha, "nig_beta": params.beta, "nig_delta": params.delta,
                      "decay_exponent": 1.0,                         # |φ| ~ exp(−δT|u|)
                      "decay_exponent2": params.delta * T})
    return feats


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------

def build_one(rng, model_name: str, hard: bool = False):
    if model_name == "VG":   params = sample_vg(rng, hard=hard)
    elif model_name == "CGMY": params = sample_cgmy(rng, hard=hard)
    elif model_name == "NIG":  params = sample_nig(rng, hard=hard)
    else: raise ValueError(model_name)

    opt = sample_option(rng, hard=hard)
    chf_fn, cum = make_chf_cum(model_name, params, opt["T"], opt["r"], opt["q"])
    if not all(math.isfinite(c) for c in cum):
        return None

    ref = reference_price(model_name, params, opt)
    if not math.isfinite(ref) or ref < 0 or ref > opt["K"] * 2:
        return None

    rec = {**opt, "model": model_name, "ref_price": ref}
    rec.update(model_features(model_name, params, opt["T"]))

    # For each filter, compute price at every N in N_GRID once; reuse across tolerances.
    price_table = {}
    for filt in FILTERS:
        prices = []
        for N in N_GRID:
            try:
                p = cos_put_price(
                    chf=chf_fn, cumulants=cum,
                    S0=opt["S0"], K=opt["K"], T=opt["T"], r=opt["r"],
                    N=N, L=L_FIXED, filter_name=filt,
                )
            except Exception:
                p = float("nan")
            prices.append(p)
        price_table[filt] = prices

    def smallest_N(filt, tol):
        for N, p in zip(N_GRID, price_table[filt]):
            if math.isfinite(p) and abs(p - ref) < tol:
                return N
        return -1

    # default labels at the headline tol
    best = None
    for filt in FILTERS:
        N_min = smallest_N(filt, TOL)
        rec[f"{filt}_N"] = N_min
        if N_min < 0:
            continue
        if best is None or N_min < best[0]:
            best = (N_min, filt)
    if best is None:
        return None
    rec["best_filter"] = best[1]
    rec["best_N"] = best[0]
    rec["best_L"] = L_FIXED

    # Multi-tolerance labels (task #4: avoid binary collapse)
    for tol in TOL_GRID:
        suffix = f"tol{int(round(-math.log10(tol)))}"
        bf, bN = None, None
        for filt in FILTERS:
            N_min = smallest_N(filt, tol)
            if N_min < 0:
                continue
            if bN is None or N_min < bN:
                bN, bf = N_min, filt
        rec[f"best_filter_{suffix}"] = bf if bf is not None else "none"
        rec[f"best_N_{suffix}"] = bN if bN is not None else -1
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-model", type=int, default=200,
                    help="samples per model (VG, CGMY, NIG)")
    ap.add_argument("--hard-skew", action="store_true",
                    help="bias sampling toward Gibbs-prone regimes")
    ap.add_argument("--qmc", action="store_true",
                    help="use scrambled Sobol' quasi-Monte-Carlo sampling for parameter draws")
    ap.add_argument("--seed", type=int, default=20260509)
    ap.add_argument("--out", default="dataset_multimodel.csv")
    args = ap.parse_args()

    if args.qmc:
        # Dimensions per instance: VG=3 model + 4 contract = 7;
        # CGMY uses 1 choice + 4 model + 4 contract = ~9; NIG = 3 model + 4 contract = 7.
        # Plus rejection-loop slack. 24 dims/instance is safely above the max.
        dims = 24
        total_pts = 3 * args.n_per_model + 200  # buffer for rejected samples
        rng = QMCRng(n_points=total_pts, dim=dims, seed=args.seed)
        print(f"Sampling mode: scrambled Sobol QMC (n_points={rng._n}, dim={dims})")
    else:
        rng = np.random.default_rng(args.seed)
        print("Sampling mode: PRNG (Mersenne Twister)")
    rows = []
    t0 = time.time()
    for model_name in ("VG", "CGMY", "NIG"):
        for i in range(args.n_per_model):
            rec = build_one(rng, model_name, hard=args.hard_skew)
            if rec is None:
                continue
            rows.append(rec)
            if (i + 1) % 25 == 0:
                dt = time.time() - t0
                print(f"  [{model_name}] {i+1}/{args.n_per_model}  elapsed={dt:.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nWrote {len(df)} rows to {args.out}")
    print("Best-filter distribution:\n", df.groupby(["model", "best_filter"]).size())


if __name__ == "__main__":
    main()
