#!/usr/bin/env python3
"""Out-of-catalogue generalization probe: does the H1' rule transfer to Meixner?

The H1' decision rule (pathA_h1prime.py) selects a (spectral filter, N) pair for
the COS pricer from four family-invariant features
``["cf_alg_order", "moneyness", "T", "s_analytic"]``.  It was fitted and
pre-registered on three Levy families only: VG, CGMY and NIG.  The Meixner
process is *not* in that catalogue.  This module asks the narrow question:

    fit the rule ONCE on the whole v5 dual-oracle dataset (all three catalogue
    families), then apply it verbatim to Meixner puts.  How often does the
    resulting price land inside the labelling tolerance eps = 1e-6 of an
    independently-verified reference price?

Nothing here is re-tuned for Meixner.  The regressors, the quantile decision
(q = 0.90), the feature list, the truncation width L = 10.0 and the tolerance
are all taken unchanged from the catalogue pipeline.

Model
-----
The Meixner process (Schoutens & Teugels 1998; Schoutens 2002) has the
characteristic function of X_t

    phi_X(u; t) = ( cos(beta/2) / cosh((alpha*u - i*beta)/2) ) ** (2*delta*t)

for alpha > 0, |beta| < pi, delta > 0.  The risk-neutral log-return
x = log(S_T/S_0) adds the mean-correcting drift

    omega = -(1/T) * log phi_X(-i; T) = 2*delta*log( cos((alpha+beta)/2) / cos(beta/2) )

so that E[exp(x)] = exp((r-q)T).  This is the same "explicit martingale
correction inside the exponent" pattern used by vg_chf / cgmy_chf / nig_chf in
cos_filters.py, and the (chf, cumulants) calling convention is identical, so the
existing cos_put_price and dual_oracle helpers accept Meixner unmodified.

|phi_X| decays like exp(-alpha*delta*T*|u|): the Meixner CF is exponentially
decaying, hence the density is C^infty (analytic), the same qualitative class as
NIG.

Feature conventions for the out-of-catalogue rows
-------------------------------------------------
* ``cf_alg_order`` is *numerically fitted*, not hand-coded: pathA_E1_smoothness's
  ``alg_order`` regresses log|phi(u)| on log u over u in [40, 400] and returns the
  clipped negative slope.  The identical procedure is applied to the Meixner CF,
  so this feature transfers with no convention decision at all.

* ``s_analytic`` IS hand-coded per family in prep_v5_features.py:
  ``(2 - Y)/2`` for CGMY and the constant ``0.5`` for VG and NIG.  The pipeline's
  own convention therefore assigns 0.5 to every family whose fractional-Sobolev
  index is not read off a CGMY-style stability parameter.  Meixner has no such
  parameter, and its CF decays exponentially exactly as NIG's does, so the
  convention the pipeline implies for Meixner is the NIG value, s_analytic = 0.5.
  That is what is used here.  Caveat, stated plainly: 0.5 is a *catalogue
  placeholder* rather than a measured smoothness index (it is equally a
  placeholder for NIG, whose density is also smooth), so this feature carries no
  Meixner-specific information into the rule.  Any transfer that happens has to
  come from cf_alg_order, moneyness and T.

Reference standard
------------------
Dual, mirroring dual_oracle.py:
  (a) unfiltered COS self-convergence on the ladder N = 2^13, 2^14, 2^15 at
      L = 12, plus an L-sensitivity check over L in {10, 12, 14}: both deltas
      must be <= TOL/20;
  (b) an independent adaptive damped Carr--Madan quadrature price
      (dual_oracle.adaptive_fourier_put_price, reused verbatim, no cosine basis
      and no FFT grid): its own tail delta must be <= TOL/20 and it must agree
      with the COS ladder to <= TOL/10.
Rows failing any leg are excluded from the hit-rate denominator and counted.
The reported reference price is the *Fourier* price, i.e. the leg that shares no
machinery with the pricer under test.

Usage: .venv/bin/python -u pathA_meixner_probe.py [--n 480] [--jobs 8]
Output: ml_pathA_meixner_probe.csv + a printed summary.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from cos_filters import FILTER_REGISTRY, cos_put_price
from dual_oracle import adaptive_fourier_put_price, high_order_cos_price
from pathA_E1_smoothness import alg_order
from pathA_h1prime import FEATS, LABEL_F, LABEL_N, QUANTILE, TOL, fit_per_filter, predict_h1prime

BASE = os.path.dirname(os.path.abspath(__file__))
V5_CSV = os.path.join(BASE, "dataset_pathA_v5_dual_oracle.csv")
OUT_CSV = os.path.join(BASE, "ml_pathA_meixner_probe.csv")

FIT_SEED = 2024
GRID_SEED = 20260829
L_FIXED = 10.0                      # same truncation width the rule was fitted under
N_GRID = [24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536]
FILTERS = list(FILTER_REGISTRY.keys())

# Catalogue contract ranges (dataset_pathA_v5_dual_oracle.csv):
# T in [0.05, 1.5], moneyness in [0.7, 1.3], r in [0, 0.1], S0 = 100, q = 0.
T_RANGE = (0.05, 1.5)
MONEYNESS_RANGE = (0.7, 1.3)
R_RANGE = (0.0, 0.10)
# Meixner parameter box for the probe.
ALPHA_RANGE = (0.1, 0.6)
BETA_RANGE = (-1.5, 1.5)
DELTA_RANGE = (0.2, 2.0)

S_ANALYTIC_MEIXNER = 0.5            # see module docstring


# ----------------------------------------------------------------------
# Meixner model
# ----------------------------------------------------------------------

@dataclass
class MeixnerParams:
    alpha: float
    beta: float
    delta: float


def validate_meixner(p: MeixnerParams) -> None:
    """Domain of the Meixner CF plus the martingale-correction requirement."""
    if not p.alpha > 0.0:
        raise ValueError(f"alpha must be positive, got {p.alpha}")
    if not p.delta > 0.0:
        raise ValueError(f"delta must be positive, got {p.delta}")
    if not abs(p.beta) < math.pi:
        raise ValueError(f"|beta| must be < pi, got {p.beta}")
    # omega needs cos((alpha+beta)/2) > 0, i.e. the first exponential moment exists.
    if not abs(p.alpha + p.beta) < math.pi:
        raise ValueError(f"|alpha+beta| must be < pi for E[S_T] to exist, got {p.alpha + p.beta}")


def meixner_omega(p: MeixnerParams) -> float:
    """Mean-correcting drift: omega = -(1/T) log phi_X(-i; T), T-independent."""
    return 2.0 * p.delta * math.log(
        math.cos(0.5 * (p.alpha + p.beta)) / math.cos(0.5 * p.beta)
    )


def _log_cosh(w: np.ndarray) -> np.ndarray:
    """Overflow-free principal log cosh(w) for complex w.

    cosh is even, so fold to Re(v) >= 0 and use
    log cosh(v) = v - log 2 + log1p(exp(-2v)), where |exp(-2v)| <= 1.
    Direct np.log(np.cosh(w)) overflows for Re(w) >~ 355, which happens
    routinely on the COS frequency grid (u up to ~1e4).
    """
    v = np.where(np.real(w) >= 0.0, w, -w)
    return v - math.log(2.0) + np.log1p(np.exp(-2.0 * v))


def meixner_chf(u, T, p: MeixnerParams, r: float, q: float = 0.0):
    """Risk-neutral characteristic function of log(S_T / S_0) for Meixner."""
    a, b, d = p.alpha, p.beta, p.delta
    drift = (r - q + meixner_omega(p)) * T
    w = 0.5 * (a * np.asarray(u, dtype=complex) - 1j * b)
    # log-form keeps the fractional power on the principal branch, matching the
    # exp(i*u*drift + T*psi) construction used by cgmy_chf / nig_chf.
    psi = 2.0 * d * (math.log(math.cos(0.5 * b)) - _log_cosh(w))
    return np.exp(1j * np.asarray(u, dtype=complex) * drift + T * psi)


def meixner_cumulants(T, p: MeixnerParams, r: float, q: float = 0.0):
    """Closed-form cumulants c1, c2, c4 of log(S_T/S_0) for Meixner.

    From f(u) = i*u*drift*T + 2*delta*T*(log cos(b/2) - log cosh((a u - i b)/2)):

        c1 = (r - q + omega)*T + alpha*delta*T*tan(beta/2)
        c2 = (alpha^2*delta*T/2) * sec^2(beta/2)        [= alpha^2*delta*T/(1+cos beta)]
        c4 = alpha^4*delta*T * sec^2(b/2) * (sec^2(b/2)/4 + tan^2(b/2)/2)

    Cross-checked against Cauchy-integral derivatives of log phi in
    meixner_cumulants_numeric / check_meixner_cumulants.
    """
    a, b, d = p.alpha, p.beta, p.delta
    sec2 = 1.0 / math.cos(0.5 * b) ** 2
    tan_ = math.tan(0.5 * b)
    c1 = (r - q + meixner_omega(p)) * T + a * d * T * tan_
    c2 = 0.5 * a * a * d * T * sec2
    c4 = a ** 4 * d * T * sec2 * (0.25 * sec2 + 0.5 * tan_ * tan_)
    return c1, c2, c4


def meixner_cumulants_numeric(T, p: MeixnerParams, r: float, q: float = 0.0,
                              rho: float = 0.25, m: int = 512):
    """c1, c2, c4 from Cauchy-integral derivatives of log phi on |u| = rho.

    log phi is analytic in a neighbourhood of 0 (cosh((a u - i b)/2) stays near
    cos(b/2) > 0 there), so f^(n)(0) = n!/(rho^n * m) * sum_j f(rho e^{i th_j})
    e^{-i n th_j} converges spectrally.  c_n = f^(n)(0) / i^n.
    """
    a, b, d = p.alpha, p.beta, p.delta
    drift = (r - q + meixner_omega(p)) * T
    th = 2.0 * math.pi * np.arange(m) / m
    z = rho * np.exp(1j * th)
    w = 0.5 * (a * z - 1j * b)
    f = 1j * z * drift + T * 2.0 * d * (math.log(math.cos(0.5 * b)) - _log_cosh(w))

    def deriv(n: int) -> complex:
        return (math.factorial(n) / (rho ** n * m)) * np.sum(f * np.exp(-1j * n * th))

    return tuple(float((deriv(n) / (1j ** n)).real) for n in (1, 2, 4))


def check_meixner_cumulants(rtol: float = 1e-8, verbose: bool = True):
    """Closed form vs Cauchy-numerical derivatives over a spread of parameters.

    Returns the worst relative deviation seen across the check grid.
    """
    worst = 0.0
    worst_where = None
    rng = np.random.default_rng(11)
    cases = [
        MeixnerParams(0.10, -1.50, 0.20), MeixnerParams(0.60, 1.50, 2.00),
        MeixnerParams(0.35, 0.00, 1.00), MeixnerParams(0.20, -0.75, 0.50),
        MeixnerParams(0.55, 1.20, 1.70),
    ]
    cases += [MeixnerParams(float(rng.uniform(*ALPHA_RANGE)),
                            float(rng.uniform(*BETA_RANGE)),
                            float(rng.uniform(*DELTA_RANGE))) for _ in range(20)]
    for p in cases:
        validate_meixner(p)
        for T in (0.05, 0.5, 1.5):
            for r in (0.0, 0.07):
                cf = meixner_cumulants(T, p, r, 0.0)
                nm = meixner_cumulants_numeric(T, p, r, 0.0)
                for name, x, y in zip(("c1", "c2", "c4"), cf, nm):
                    rel = abs(x - y) / max(1e-14, abs(y))
                    if rel > worst:
                        worst, worst_where = rel, (name, p, T, r, x, y)
    if verbose:
        nm, p, T, r, x, y = worst_where
        print(f"cumulant closed-form vs Cauchy-numerical: worst rel dev {worst:.3e} "
              f"on {nm} at alpha={p.alpha:.3f} beta={p.beta:.3f} delta={p.delta:.3f} "
              f"T={T} r={r} (closed {x:.12g} vs numeric {y:.12g}) "
              f"-> {'AGREE' if worst < rtol else 'DISAGREE'}")
    return worst


# ----------------------------------------------------------------------
# Probe grid
# ----------------------------------------------------------------------

def sample_grid(n: int, seed: int = GRID_SEED) -> list[dict]:
    """Deterministic seeded draw of n Meixner instances + contracts."""
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n:
        p = MeixnerParams(alpha=float(rng.uniform(*ALPHA_RANGE)),
                          beta=float(rng.uniform(*BETA_RANGE)),
                          delta=float(rng.uniform(*DELTA_RANGE)))
        try:
            validate_meixner(p)
        except ValueError:
            continue
        mny = float(rng.uniform(*MONEYNESS_RANGE))
        rows.append(dict(
            model="Meixner",
            mx_alpha=p.alpha, mx_beta=p.beta, mx_delta=p.delta,
            S0=100.0, K=100.0 * mny, moneyness=mny,
            T=float(rng.uniform(*T_RANGE)), r=float(rng.uniform(*R_RANGE)), q=0.0,
        ))
    return rows


def row_params(row) -> MeixnerParams:
    return MeixnerParams(alpha=float(row["mx_alpha"]), beta=float(row["mx_beta"]),
                         delta=float(row["mx_delta"]))


def row_chf_cum(row):
    p = row_params(row)
    T, r, q = float(row["T"]), float(row["r"]), float(row["q"])
    return (lambda u: meixner_chf(u, T, p, r, q)), meixner_cumulants(T, p, r, q)


# ----------------------------------------------------------------------
# Dual reference standard
# ----------------------------------------------------------------------

def meixner_dual_reference(row, tol: float = TOL,
                           stability_fraction: float = 1 / 20,
                           agreement_fraction: float = 1 / 10) -> dict:
    """COS N/L self-convergence (unfiltered) + independent adaptive quadrature."""
    chf, cum = row_chf_cum(row)
    kw = dict(S0=float(row["S0"]), K=float(row["K"]), T=float(row["T"]),
              r=float(row["r"]), q=float(row["q"]))
    stability_limit = tol * stability_fraction
    agreement_limit = tol * agreement_fraction
    out = {"ref_cos_price": float("nan"), "ref_fourier_price": float("nan"),
           "cos_n_delta": float("inf"), "cos_l_delta": float("inf"),
           "fourier_tail_delta": float("inf"), "oracle_disagreement": float("inf"),
           "integration_warnings": -1, "cos_stable": False, "fourier_stable": False,
           "agreement_ok": False, "accepted": False, "fail_reason": ""}
    try:
        cos_price, n_delta, l_delta = high_order_cos_price(
            chf, cum, n_ladder=(8192, 16384, 32768), l_ladder=(10.0, 12.0, 14.0),
            filter_name="none", **kw)
    except Exception as exc:                                   # pragma: no cover
        out["fail_reason"] = f"cos:{type(exc).__name__}"
        return out
    try:
        f_price, tail_delta, nwarn, _u = adaptive_fourier_put_price(
            chf, alpha=0.25, tail_target=stability_limit, **kw)
    except Exception as exc:                                   # pragma: no cover
        out["fail_reason"] = f"fourier:{type(exc).__name__}"
        return out

    finite = all(math.isfinite(x) for x in (cos_price, f_price, n_delta, l_delta, tail_delta))
    dis = abs(cos_price - f_price) if finite else float("inf")
    cos_stable = finite and n_delta <= stability_limit and l_delta <= stability_limit
    fourier_stable = finite and tail_delta <= stability_limit and nwarn == 0
    agreement_ok = finite and dis <= agreement_limit
    reasons = []
    if not finite:
        reasons.append("nonfinite")
    if not cos_stable:
        reasons.append("cos_unstable")
    if not fourier_stable:
        reasons.append("fourier_unstable")
    if not agreement_ok:
        reasons.append("disagreement")
    out.update(ref_cos_price=float(cos_price), ref_fourier_price=float(f_price),
               cos_n_delta=float(n_delta), cos_l_delta=float(l_delta),
               fourier_tail_delta=float(tail_delta), oracle_disagreement=float(dis),
               integration_warnings=int(nwarn), cos_stable=bool(cos_stable),
               fourier_stable=bool(fourier_stable), agreement_ok=bool(agreement_ok),
               accepted=bool(cos_stable and fourier_stable and agreement_ok),
               fail_reason=",".join(reasons))
    return out


def oracle_min_N(row, ref: float, tol: float = TOL) -> dict:
    """Per-filter smallest N on the catalogue N_GRID reaching |price-ref| < tol."""
    chf, cum = row_chf_cum(row)
    kw = dict(S0=float(row["S0"]), K=float(row["K"]), T=float(row["T"]), r=float(row["r"]))
    res = {}
    best = None
    for filt in FILTERS:
        got = -1
        for N in N_GRID:
            try:
                pr = cos_put_price(chf=chf, cumulants=cum, N=N, L=L_FIXED,
                                   filter_name=filt, **kw)
            except Exception:
                continue
            if math.isfinite(pr) and abs(pr - ref) < tol:
                got = N
                break
        res[f"{filt}_N"] = got
        if got > 0 and (best is None or got < best[0]):
            best = (got, filt)
    res["oracle_N"] = best[0] if best else -1
    res["oracle_filter"] = best[1] if best else "none"
    return res


def carr_madan_call(chf, *, S0: float, K: float, T: float, r: float, q: float = 0.0,
                    alpha: float = 0.25, u_max: float = 2000.0) -> float:
    """Damped Carr--Madan CALL price by adaptive quadrature (independent of COS).

    Same damped transform dual_oracle.adaptive_fourier_put_price uses, stopped
    before its parity conversion, so the call is obtained directly rather than
    from a put.  Used to test put-call parity against the COS put.
    """
    from scipy.integrate import quad

    log_strike = math.log(K / S0)

    def integrand(u: float) -> float:
        denom = (alpha * alpha + alpha - u * u) + 1j * (2.0 * alpha + 1.0) * u
        transformed = math.exp(-r * T) * chf(u - 1j * (alpha + 1.0)) / denom
        return float(np.real(np.exp(-1j * u * log_strike) * transformed))

    integral, _ = quad(integrand, 0.0, u_max, epsabs=1e-12, epsrel=1e-12, limit=800)
    return float(S0 * math.exp(-alpha * log_strike) * integral / math.pi)


def _worker(row: dict) -> dict:
    rec = dict(row)
    rec.update(meixner_dual_reference(row))
    ref = rec["ref_fourier_price"]
    if rec["accepted"] and math.isfinite(ref):
        rec.update(oracle_min_N(row, ref))
    chf, _cum = row_chf_cum(row)
    rec["cf_alg_order"] = alg_order(chf)
    rec["s_analytic"] = S_ANALYTIC_MEIXNER
    return rec


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------

def price_at(row, filt: str, N: int) -> float:
    chf, cum = row_chf_cum(row)
    try:
        return float(cos_put_price(chf=chf, cumulants=cum, S0=float(row["S0"]),
                                   K=float(row["K"]), T=float(row["T"]),
                                   r=float(row["r"]), N=int(max(8, N)), L=L_FIXED,
                                   filter_name=str(filt)))
    except Exception:
        return float("nan")


def bucket_table(df: pd.DataFrame, col: str, edges, labels) -> pd.DataFrame:
    b = pd.cut(df[col], bins=edges, labels=labels, include_lowest=True)
    g = df.groupby(b, observed=False)["hit"]
    return pd.DataFrame({"n": g.size(), "hit_rate_pct": 100.0 * g.mean()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=480)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--csv", default=V5_CSV)
    args = ap.parse_args()
    t0 = time.time()

    print("=" * 74)
    print("Meixner out-of-catalogue probe of the H1' (filter, N) rule")
    print("=" * 74)

    # 1. Model sanity ---------------------------------------------------
    worst = check_meixner_cumulants()
    if worst >= 1e-8:
        print("  WARNING: closed forms disagree with the numerical route; "
              "the numerical route is authoritative.")

    p_demo = MeixnerParams(0.3, -0.5, 1.0)
    phi0 = meixner_chf(np.array([0.0]), 1.0, p_demo, 0.05)[0]
    uu = np.linspace(-500, 500, 4001)
    mod_max = float(np.max(np.abs(meixner_chf(uu, 1.0, p_demo, 0.05))))
    print(f"CF sanity: phi(0) = {phi0.real:.15f}{phi0.imag:+.3e}i ; "
          f"max|phi| over u in [-500,500] = {mod_max:.12f}")
    assert abs(phi0 - 1.0) < 1e-12 and mod_max <= 1.0 + 1e-12

    demo = dict(model="Meixner", mx_alpha=0.3, mx_beta=-0.5, mx_delta=1.0,
                S0=100.0, K=100.0, moneyness=1.0, T=1.0, r=0.05, q=0.0)
    chf_d, _ = row_chf_cum(demo)
    prev = None
    print("put-call parity (COS put vs independent Carr-Madan call) + monotonicity, "
          "N=2^15 unfiltered:")
    for K in (80.0, 90.0, 100.0, 110.0, 120.0):
        put = price_at_hi(dict(demo, K=K))
        call = carr_madan_call(chf_d, S0=100.0, K=K, T=1.0, r=0.05, q=0.0)
        gap = abs((call - put) - (100.0 - K * math.exp(-0.05)))
        print(f"  K={K:6.1f}  COS put={put:12.8f}  CM call={call:12.8f}  "
              f"parity gap={gap:.3e}")
        assert gap < 1e-8, f"put-call parity violated at K={K}: {gap:.3e}"
        if prev is not None:
            assert put > prev, "put must be increasing in K"
        prev = put

    # 2. Fit the H1' rule ONCE on the full catalogue --------------------
    print(f"\nFitting H1' rule on {os.path.basename(args.csv)} "
          f"(all of VG+CGMY+NIG, seed {FIT_SEED}, quantile {QUANTILE}) ...")
    cat = pd.read_csv(args.csv)
    cat = cat[cat[LABEL_N] > 0].reset_index(drop=True)
    regs = fit_per_filter(cat, FIT_SEED)
    print(f"  {len(cat)} catalogue rows; {len(regs)} per-filter regressors: {sorted(regs)}")

    # 3. Probe grid + dual reference ------------------------------------
    rows = sample_grid(args.n)
    print(f"\nDual-standard reference for {len(rows)} Meixner instances "
          f"({args.jobs} workers) ...")
    with Pool(args.jobs) as pool:
        recs = pool.map(_worker, rows, chunksize=4)
    df = pd.DataFrame(recs)
    n_total = len(df)
    n_acc = int(df["accepted"].sum())
    print(f"  eligible {n_acc}/{n_total}; excluded {n_total - n_acc}")
    if n_total - n_acc:
        print("  exclusion reasons:")
        for reason, cnt in df.loc[~df["accepted"], "fail_reason"].value_counts().items():
            print(f"    {reason:<40} {cnt}")
    print(f"  eligibility legs: cos_stable {int(df['cos_stable'].sum())}, "
          f"fourier_stable {int(df['fourier_stable'].sum())}, "
          f"agreement_ok {int(df['agreement_ok'].sum())}")

    ok = df[df["accepted"]].reset_index(drop=True)
    if not len(ok):
        raise SystemExit("no eligible Meixner rows; nothing to report")

    # 4. Predict, re-price, score ---------------------------------------
    X = ok[FEATS].to_numpy()
    yfp, yNp = predict_h1prime(regs, X)
    ok["pred_filter"] = yfp
    ok["pred_N"] = yNp
    ref = ok["ref_fourier_price"].to_numpy()
    prices = np.array([price_at(ok.iloc[i], yfp[i], yNp[i]) for i in range(len(ok))])
    err = np.abs(prices - ref)
    ok["pred_price"] = prices
    ok["abs_err"] = err
    ok["hit"] = (err < TOL).astype(int)

    # 1-NN comparator, same features, trained on the same catalogue rows.
    knn = KNeighborsClassifier(n_neighbors=1, n_jobs=-1)
    knn.fit(cat[FEATS].to_numpy(), cat[LABEL_F].to_numpy())
    knn_f = knn.predict(X)
    knn_N = int(np.median(cat[LABEL_N].to_numpy()))
    knn_err = np.abs(np.array([price_at(ok.iloc[i], knn_f[i], knn_N)
                               for i in range(len(ok))]) - ref)
    ok["knn_filter"] = knn_f
    ok["knn_N"] = knn_N
    ok["knn_abs_err"] = knn_err
    ok["knn_hit"] = (knn_err < TOL).astype(int)

    # Catalogue-style non-learned baselines for context.
    best_fixed = pd.Series(cat[LABEL_F]).value_counts().idxmax()
    med_N = int(np.median(cat[LABEL_N].to_numpy()))
    sbf_err = np.abs(np.array([price_at(ok.iloc[i], best_fixed, med_N)
                               for i in range(len(ok))]) - ref)
    ok["sbf_hit"] = (sbf_err < TOL).astype(int)

    ok.to_csv(OUT_CSV, index=False)

    # 5. Summary ---------------------------------------------------------
    hit = float(ok["hit"].mean()) * 100
    print("\n" + "=" * 74)
    print(f"HEADLINE  H1' rule on Meixner: {hit:.1f}% within eps={TOL:g}  "
          f"(n = {len(ok)} eligible of {n_total} drawn)")
    print(f"  1-NN comparator (filter=1-NN, N=median catalogue N={knn_N}): "
          f"{ok['knn_hit'].mean() * 100:.1f}%")
    print(f"  single-best-fixed ('{best_fixed}', N={med_N}):              "
          f"{ok['sbf_hit'].mean() * 100:.1f}%")
    print(f"  catalogue LOFO reference (thesis H1' six-seed mean): 70-72% band")

    print("\nBy moneyness bucket:")
    print(bucket_table(ok, "moneyness", [0.7, 0.9, 1.1, 1.3],
                       ["0.7-0.9", "0.9-1.1", "1.1-1.3"]).to_string())
    print("\nBy maturity bucket:")
    print(bucket_table(ok, "T", [0.05, 0.3, 0.8, 1.5],
                       ["0.05-0.3", "0.3-0.8", "0.8-1.5"]).to_string())
    print("\nBy CF-decay bucket (cf_alg_order):")
    qs = ok["cf_alg_order"].quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
    print(bucket_table(ok, "cf_alg_order", qs, ["low", "mid", "high"]).to_string())

    print("\nChosen filter distribution:")
    print(ok["pred_filter"].value_counts().to_string())
    print(f"\nmean predicted N = {ok['pred_N'].mean():.1f}   "
          f"mean oracle minimal N = {ok['oracle_N'].mean():.1f}   "
          f"(unreachable oracle rows: {int((ok['oracle_N'] < 0).sum())})")
    reach = ok[ok["oracle_N"] > 0]
    if len(reach):
        print(f"N*/N_oracle ratio (reachable rows, n={len(reach)}): "
              f"mean {float((reach['pred_N'] / reach['oracle_N']).mean()):.2f}")
    print("\nSample rows (predicted vs oracle-minimal):")
    cols = ["mx_alpha", "mx_beta", "mx_delta", "T", "moneyness", "cf_alg_order",
            "pred_filter", "pred_N", "oracle_filter", "oracle_N", "abs_err", "hit"]
    print(ok[cols].head(10).to_string(index=False,
                                      float_format=lambda v: f"{v:.4g}"))
    print(f"\nWrote {OUT_CSV}")
    print(f"Done in {time.time() - t0:.0f}s")


def price_at_hi(row, N: int = 2 ** 15) -> float:
    chf, cum = row_chf_cum(row)
    return float(cos_put_price(chf=chf, cumulants=cum, S0=float(row["S0"]),
                               K=float(row["K"]), T=float(row["T"]), r=float(row["r"]),
                               N=N, L=12.0, filter_name="none"))


if __name__ == "__main__":
    main()
